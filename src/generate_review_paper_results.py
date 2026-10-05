#!/usr/bin/env python3
"""
Generate review-paper figures and Table VII metrics: heading baseline vs MPC (yaml).

**Important:** MPC rollouts use the same configuration as ``run.py`` ``scenario_1``:
predefined sail schedule, ``sail_sampletime=0.5``, same ``LinearMPCFromYAML`` config,
and the global ``simulation.environment`` (physics reads that object directly).

The only difference between baseline and MPC is ``mpc_tracker=None`` vs the yaml MPC.

By default this script runs **synthetic wind cases** (beam reach, close reach, …) for
Table VII — not the YAML wind in ``run.py``. Use ``--like-run-py`` to match
``scenario_1`` (YAML wind, 800 s, 10k waypoints) when comparing trajectories to
``run.py``.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SAILBOAT_PATH_ID", "1")
os.environ.setdefault("SAILBOAT_MPC_QUIET", "1")

from generate_global_traj import generate_global_trajectory
from ieee_plot_style import apply_ieee_style
from path_guidance import (
    infer_polyline_closed,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
    wrap_pi,
)
from simulation import (
    POS_X,
    POS_Y,
    YAW,
    YAW_RATE,
    VEL_X,
    VEL_Y,
    ROLL,
    RUDDER_ANGLE,
    SAIL_ANGLE,
    TRUE_WIND,
    WAVE,
    WATER_CURRENT,
    YAW_TIMECONSTANT,
    TrueWind,
    Wave,
    actor_dynamics,
    environment,
    param_dict,
    pi,
)
import mpc_linear_from_yaml as mpc_yaml
from run import init_data_arrays, init_integrator, simulate

try:
    from gusts import GustGenerator
except Exception:
    GustGenerator = None
try:
    from waves import JONSWAP
except Exception:
    JONSWAP = None


RUDDER_SAT_RAD = 85.0 * pi / 180.0
SAIL_SAT_RAD = 48.0 * pi / 180.0
WaterCurrent = namedtuple("WaterCurrent", "x, y, speed, direction")


@dataclass
class CaseSpec:
    name: str
    label: str
    wind_strength: float
    wind_direction_deg: float  # simulator YAML convention (wind vector direction)
    gust_sigma: float
    wave_enabled: bool
    current_speed: float
    current_direction_deg: float


@dataclass
class RolloutResult:
    case: CaseSpec
    controller: str
    t: np.ndarray
    x: np.ndarray
    r: np.ndarray
    sail: np.ndarray
    ref_heading: np.ndarray
    cross_track: np.ndarray
    heading_err: np.ndarray
    metrics: dict[str, float]


def _course_heading(traj_xy: np.ndarray) -> float:
    if traj_xy.shape[0] < 2:
        return 0.0
    dx = float(traj_xy[1, 0] - traj_xy[0, 0])
    dy = float(traj_xy[1, 1] - traj_xy[0, 1])
    return math.atan2(dy, dx)


def _wind_deg_from_course(course_deg: float, twa_deg: float) -> float:
    """Wind vector direction [deg] for true-wind angle ``twa_deg`` off the bow."""
    return course_deg + twa_deg


def default_cases(traj_xy: np.ndarray) -> list[CaseSpec]:
    course = math.degrees(_course_heading(traj_xy))
    return [
        CaseSpec(
            name="beam_reach",
            label="Beam reach",
            wind_strength=10.0,
            wind_direction_deg=_wind_deg_from_course(course, 90.0),
            gust_sigma=1.0,
            wave_enabled=True,
            current_speed=0.5,
            current_direction_deg=45.0,
        ),
        CaseSpec(
            name="close_reach",
            label="Close reach",
            wind_strength=10.0,
            wind_direction_deg=_wind_deg_from_course(course, 45.0),
            gust_sigma=1.0,
            wave_enabled=True,
            current_speed=0.5,
            current_direction_deg=45.0,
        ),
        CaseSpec(
            name="upwind",
            label="Upwind/infeasible",
            wind_strength=10.0,
            wind_direction_deg=_wind_deg_from_course(course, 10.0),
            gust_sigma=1.0,
            wave_enabled=True,
            current_speed=0.5,
            current_direction_deg=45.0,
        ),
        CaseSpec(
            name="high_disturbance",
            label="High disturbance",
            wind_strength=12.0,
            wind_direction_deg=_wind_deg_from_course(course, 90.0),
            gust_sigma=2.0,
            wave_enabled=True,
            current_speed=0.8,
            current_direction_deg=45.0,
        ),
    ]


def yaml_case_like_run_py() -> CaseSpec:
    """Wind/current matching ``run.scenario_1`` (``sim_params_config.yaml``)."""
    init = param_dict["simulator"]["initial"]
    gusts = init.get("gusts", {})
    return CaseSpec(
        name="yaml_run_py",
        label="YAML (run.py default)",
        wind_strength=float(init.get("wind_strength", 10.0)),
        wind_direction_deg=float(init.get("wind_direction", -45.0)),
        gust_sigma=float(gusts.get("sigma", 1.0)),
        wave_enabled=True,
        current_speed=float(init.get("water_current_speed", 0.5)),
        current_direction_deg=float(init.get("water_current_direction", 45.0)),
    )


def _baseline_controller_label(baseline: str, use_mpc: bool) -> str:
    if use_mpc:
        return "MPC"
    if baseline == "pid":
        return "Dual PID"
    return "Heading baseline"


def _make_dual_pid_controllers(sampletime: float):
    """Explicit PID rudder + PI sail for the nonlinear plant."""
    from linear_pid_controller import LinearHeadingPID, LinearSailPI

    return (
        LinearHeadingPID(sampletime, kp=0.35, ki=0.08, kd=0.04),
        LinearSailPI(sampletime, kp=1.0, ki=0.25),
    )


def _make_predefined_sail(N_steps: int, sampletime: float) -> np.ndarray:
    """Same schedule as ``run.scenario_1`` → ``set_predefined_sail_angle2()``."""
    arr = np.ones(N_steps + 1)
    arr[: int(30 / sampletime)] = 48 * pi / 180
    arr[int(30 / sampletime) : int(50 / sampletime)] = 48 * pi / 180
    arr[int(58 / sampletime) :] = 41 * pi / 180
    return arr


def _mpc_config(path_id: int, sampletime: float) -> mpc_yaml.LinearMPCConfig:
    """Same LinearMPC weights for every path."""
    _mpc_ref = os.environ.get("SAILBOAT_MPC_REFERENCE", "waypoint").strip().lower()
    if _mpc_ref not in ("waypoint", "arclength"):
        _mpc_ref = "waypoint"
    return mpc_yaml.LinearMPCConfig(
        horizon=50, dt=sampletime, reference_mode=_mpc_ref
    )


def _apply_case_to_environment(
    case: CaseSpec, wind: TrueWind, *, disturbances_on: bool = True
) -> None:
    """Configure global ``environment`` like ``run.scenario_1`` (physics uses this)."""
    environment[SAIL_ANGLE] = 0.0
    environment[RUDDER_ANGLE] = 0.0
    environment[TRUE_WIND] = wind

    use_waves = disturbances_on and case.wave_enabled
    if use_waves and JONSWAP is not None:
        waves_cfg = param_dict["simulator"]["initial"].get("waves", {})
        wave_dir_deg = float(param_dict["simulator"]["initial"].get("wave_direction", 0.0))
        environment[WAVE] = JONSWAP(
            wind_speed=float(waves_cfg.get("wind_speed", 5.0)),
            wind_dir=wave_dir_deg * pi / 180.0,
            gamma=float(waves_cfg.get("gamma", 3.3)),
            num_components=int(waves_cfg.get("num_components", 256)),
            seed=waves_cfg.get("seed", 0),
        )
    else:
        environment[WAVE] = Wave(2.0, 0.0, 0.0)

    cs = float(case.current_speed) if disturbances_on else 0.0
    cdir = case.current_direction_deg * pi / 180.0
    environment[WATER_CURRENT] = WaterCurrent(
        cs * math.cos(cdir), cs * math.sin(cdir), cs, cdir
    )
    from simulation import sync_physics_environment

    sync_physics_environment(environment)


def _cross_track_series(geom, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    ct = np.zeros(px.shape[0], dtype=float)
    for i in range(px.shape[0]):
        s, si, u = project_point_on_polyline_geom(geom, float(px[i]), float(py[i]))
        sj = int(geom.sj_idx[si])
        ax, ay = float(geom.traj[si, 0]), float(geom.traj[si, 1])
        bx, by = float(geom.traj[sj, 0]), float(geom.traj[sj, 1])
        qx = ax + float(u) * (bx - ax)
        qy = ay + float(u) * (by - ay)
        ct[i] = math.hypot(float(px[i]) - qx, float(py[i]) - qy)
    return ct


def _compute_metrics(
    t: np.ndarray,
    x: np.ndarray,
    r: np.ndarray,
    sail: np.ndarray,
    ref_heading: np.ndarray,
    cross_track: np.ndarray,
    heading_err: np.ndarray,
) -> dict[str, float]:
    spd = np.hypot(x[VEL_X, :], x[VEL_Y, :])
    return {
        "cte_rms_m": float(np.sqrt(np.mean(cross_track**2))),
        "cte_p95_m": float(np.percentile(cross_track, 95)),
        "heading_rms_deg": float(np.degrees(np.sqrt(np.mean(heading_err**2)))),
        "max_roll_deg": float(np.degrees(np.max(np.abs(x[ROLL, :])))),
        "rudder_sat_pct": float(100.0 * np.mean(np.abs(r) >= 0.95 * RUDDER_SAT_RAD)),
        "sail_sat_pct": float(100.0 * np.mean(np.abs(sail) >= 0.95 * SAIL_SAT_RAD)),
        "mean_speed_ms": float(np.mean(spd)),
        "path_len_m": float(
            np.sum(np.hypot(np.diff(x[POS_X, :]), np.diff(x[POS_Y, :])))
        ),
    }


def rollout(
    case: CaseSpec,
    *,
    use_mpc: bool,
    t_end: float,
    path_id: int,
    traj_n: int,
    gust_seed: int = 1,
    baseline: str = "heading",
    disturbances_on: bool = True,
    controller_label: str | None = None,
) -> RolloutResult:
    traj, _, _ = generate_global_trajectory(path_selected=path_id, N=traj_n)
    traj_xy = np.asarray(traj, dtype=float)[:, :2]
    geom = prepare_polyline_geometry(traj_xy, infer_polyline_closed(traj_xy))

    wd = case.wind_direction_deg * pi / 180.0
    ws = float(case.wind_strength)
    wind = TrueWind(ws * math.cos(wd), ws * math.sin(wd), ws, wd)
    _apply_case_to_environment(case, wind, disturbances_on=disturbances_on)

    sampletime = 0.1
    sail_sampletime = 0.5  # same as run.scenario_1
    N_steps = int(t_end / sampletime)
    n_states = 14 if actor_dynamics else 12
    x0 = np.zeros(n_states)
    x0[POS_X] = float(traj_xy[0, 0])
    x0[POS_Y] = float(traj_xy[0, 1])
    x0[YAW] = _course_heading(traj_xy)
    if actor_dynamics:
        from simulation import SAIL_STATE

        x0[SAIL_STATE] = 48 * pi / 180

    x, t, r, sail, ref_heading = init_data_arrays(n_states, N_steps, x0)
    integrator, controller = init_integrator(x0, sampletime)
    controller.calculate_controller_params(
        YAW_TIMECONSTANT,
        Q=np.diag(np.array([1e-1, 100.0, 25.0], dtype=float)) * 0.001,
        r=np.array([[1000.0]], dtype=float),
    )

    mpc_tracker = None
    if use_mpc:
        mpc_tracker = mpc_yaml.LinearMPCFromYAML(_mpc_config(path_id, sampletime))

    gust_gen = None
    reset_interval = None
    gusts_cfg = param_dict["simulator"]["initial"].get("gusts", {})
    if (
        disturbances_on
        and GustGenerator is not None
        and gusts_cfg.get("enabled", False)
        and float(case.gust_sigma) > 0.0
    ):
        gust_gen = GustGenerator(
            tau=float(gusts_cfg.get("tau", 5.0)),
            sigma=float(case.gust_sigma),
            seed=gust_seed,
        )
        reset_interval = float(gusts_cfg.get("reset_interval", 20.0))

    ref_points = np.zeros((N_steps + 1, 2))
    wind_log = np.zeros((N_steps + 1, 2))
    aw_log = np.zeros((N_steps + 1, 2))

    pid_heading = None
    pid_sail = None
    sail_sched = None
    if baseline == "pid" and not use_mpc:
        pid_heading, pid_sail = _make_dual_pid_controllers(sampletime)
    elif not use_mpc:
        sail_sched = _make_predefined_sail(N_steps, sampletime)

    x, t, _, _, _, sail, r, _ = simulate(
        N_steps,
        x,
        t,
        r,
        sail,
        environment,
        controller,
        integrator,
        sampletime,
        sail_sampletime,
        traj,
        wind,
        sail_sched,
        gust_gen,
        reset_interval,
        False,
        mpc_tracker,
        ref_heading,
        ref_points,
        wind_log_arr=wind_log,
        apparent_wind_log_arr=aw_log,
        pid_heading=pid_heading,
        pid_sail=pid_sail,
    )

    ct = _cross_track_series(geom, x[POS_X, :], x[POS_Y, :])
    he = np.array(
        [wrap_pi(float(ref_heading[i]) - float(x[YAW, i])) for i in range(t.shape[0])]
    )
    if controller_label is not None:
        ctrl = controller_label
    else:
        ctrl = _baseline_controller_label(baseline, use_mpc)
    m = _compute_metrics(t, x, r, sail, ref_heading, ct, he)
    return RolloutResult(
        case=case,
        controller=ctrl,
        t=t,
        x=x,
        r=r,
        sail=sail,
        ref_heading=ref_heading,
        cross_track=ct,
        heading_err=he,
        metrics=m,
    )


def _save_pdf(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(res: RolloutResult, traj_xy: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot(traj_xy[:, 0], traj_xy[:, 1], "k--", lw=0.9, label="Reference")
    ax.plot(res.x[POS_X, :], res.x[POS_Y, :], color="#1f77b4", lw=1.0, label="Boat")
    ax.scatter(res.x[POS_X, 0], res.x[POS_Y, 0], s=12, c="g", zorder=5)
    ax.scatter(res.x[POS_X, -1], res.x[POS_Y, -1], s=12, c="r", zorder=5)
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(res.controller)
    fig.tight_layout()
    _save_pdf(fig, out)


def plot_errors(res: RolloutResult, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
    axes[0].plot(res.t, res.cross_track, color="#d62728")
    axes[0].set_ylabel("Cross-track (m)")
    axes[0].set_title(res.controller)
    axes[1].plot(res.t, np.degrees(res.heading_err), color="#2ca02c")
    axes[1].set_ylabel("Heading err. (deg)")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    _save_pdf(fig, out)


def plot_inputs(res: RolloutResult, out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
    axes[0].plot(res.t, np.degrees(res.r), color="#1f77b4")
    axes[0].axhline(np.degrees(RUDDER_SAT_RAD), color="0.5", ls=":", lw=0.8)
    axes[0].axhline(-np.degrees(RUDDER_SAT_RAD), color="0.5", ls=":", lw=0.8)
    axes[0].set_ylabel("Rudder (deg)")
    axes[0].set_title(res.controller)
    axes[1].plot(res.t, np.degrees(res.sail), color="#ff7f0e")
    axes[1].axhline(np.degrees(SAIL_SAT_RAD), color="0.5", ls=":", lw=0.8)
    axes[1].set_ylabel("Sail (deg)")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    _save_pdf(fig, out)


def plot_roll(res: RolloutResult, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.plot(res.t, np.degrees(res.x[ROLL, :]), color="#9467bd")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Roll $\\phi$ (deg)")
    ax.set_title(res.controller)
    fig.tight_layout()
    _save_pdf(fig, out)


def write_table(results: list[RolloutResult], out_md: Path) -> None:
    lines = [
        "# Table VII — Controller comparison (identical wind–wave realizations per case)\n",
        "",
        "Simulations: path 1, `LinearMPCFromYAML` vs baseline (heading PI or dual PID), "
        "JONSWAP waves + Ornstein–Uhlenbeck gusts (shared seed per case), "
        "water current from case spec.\n",
        "",
        "| Case | Controller | CTE RMS [m] | CTE 95% [m] | Heading RMS [deg] | max |φ| [deg] | Rudder sat. [%] | Sail sat. [%] |",
        "|------|------------|-------------|-------------|-------------------|---------------|-----------------|---------------|",
    ]
    controllers = sorted({r.controller for r in results if r.controller != "MPC"})
    baseline_ctrl = controllers[0] if controllers else "Heading baseline"
    for case in {r.case.name: r.case for r in results}.values():
        for ctrl in (baseline_ctrl, "MPC"):
            row = next(r for r in results if r.case.name == case.name and r.controller == ctrl)
            m = row.metrics
            lines.append(
                "| %s | %s | %.2f | %.2f | %.1f | %.1f | %.1f | %.1f |"
                % (
                    case.label,
                    ctrl,
                    m["cte_rms_m"],
                    m["cte_p95_m"],
                    m["heading_rms_deg"],
                    m["max_roll_deg"],
                    m["rudder_sat_pct"],
                    m["sail_sat_pct"],
                )
            )
        lines.append("")
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Review paper baseline vs MPC results.")
    p.add_argument("--t-end", type=float, default=400.0)
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--traj-points", type=int, default=2000)
    p.add_argument("--out-dir", type=str, default="figures")
    p.add_argument(
        "--quick",
        action="store_true",
        help="Run only beam-reach case (for figure generation).",
    )
    p.add_argument(
        "--like-run-py",
        action="store_true",
        help="Match run.py scenario_1: YAML wind, t_end=800, traj_points=10000 (or SAILBOAT_TRAJ_POINTS).",
    )
    p.add_argument(
        "--baseline",
        choices=("heading", "pid"),
        default="heading",
        help="Baseline controller: heading PI + predefined sail (default), or dual PID rudder+sail.",
    )
    args = p.parse_args()

    if args.like_run_py:
        if args.t_end == 400.0:
            args.t_end = 800.0
        if args.traj_points == 2000:
            args.traj_points = int(os.environ.get("SAILBOAT_TRAJ_POINTS", "10000"))

    apply_ieee_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traj, _, _ = generate_global_trajectory(path_selected=args.path_id, N=args.traj_points)
    traj_xy = np.asarray(traj, dtype=float)[:, :2]
    if args.like_run_py:
        cases = [yaml_case_like_run_py()]
        figure_case = "yaml_run_py"
    else:
        cases = default_cases(traj_xy)
        figure_case = "beam_reach"
        if args.quick:
            cases = [cases[0]]
            figure_case = cases[0].name

    all_results: list[RolloutResult] = []
    for case in cases:
        print("Case: %s" % case.label)
        for use_mpc in (False, True):
            label = "MPC" if use_mpc else "baseline"
            print("  %s ..." % label, flush=True)
            res = rollout(
                case,
                use_mpc=use_mpc,
                t_end=args.t_end,
                path_id=args.path_id,
                traj_n=args.traj_points,
                gust_seed=1,
                baseline=args.baseline,
            )
            all_results.append(res)
            print(
                "    CTE RMS=%.2f m, heading RMS=%.1f deg, max roll=%.1f deg"
                % (
                    res.metrics["cte_rms_m"],
                    res.metrics["heading_rms_deg"],
                    res.metrics["max_roll_deg"],
                )
            )

    baseline_ctrl = _baseline_controller_label(args.baseline, False)
    base_res = next(
        r for r in all_results if r.case.name == figure_case and r.controller == baseline_ctrl
    )
    mpc_res = next(r for r in all_results if r.case.name == figure_case and r.controller == "MPC")

    fig_prefix = "pid" if args.baseline == "pid" else "baseline"
    plot_trajectory(base_res, traj_xy, out_dir / ("%strajectory.pdf" % fig_prefix))
    plot_trajectory(mpc_res, traj_xy, out_dir / "mpctrajectory.pdf")
    plot_errors(base_res, out_dir / ("%serrors.pdf" % fig_prefix))
    plot_errors(mpc_res, out_dir / "mpcerrors.pdf")
    plot_inputs(base_res, out_dir / ("%sinputs.pdf" % fig_prefix))
    plot_inputs(mpc_res, out_dir / "mpcinputs.pdf")
    plot_roll(base_res, out_dir / ("%sroll.pdf" % fig_prefix))
    plot_roll(mpc_res, out_dir / "mpcroll.pdf")

    table_path = Path("review_paper_table_vii.md")
    write_table(all_results, table_path)
    print("\nFigures ->", out_dir.resolve())
    print("Table   ->", table_path.resolve())


if __name__ == "__main__":
    main()
