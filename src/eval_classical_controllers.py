#!/usr/bin/env python3
"""Paper-style path-1 eval for classical heading controllers (Phase C).

Uses ``run.simulate`` (same plant / guidance as scenario_1), not the gym env.
Controllers: Riccati, MRAC, continuous SMC, event-triggered SMC.
Default sail: predefined schedule (matches table-MPC plant); optional AW.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import namedtuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy import diag, ones, pi, zeros

import run as run_mod
from generate_global_traj import generate_global_trajectory
from heading_controller import heading_controller
from mrac_heading_controller import MRACHeadingController
from path_guidance import (
    downsample_trajectory,
    infer_polyline_closed,
    point_at_arc_length_geom,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
)
from run_py_physics import (
    DEFAULT_TRAJ_POINTS,
    MAX_CONTROL_TRAJ_POINTS,
    build_run_py_environment,
    create_gust_generator,
)
from simulation import (
    POS_X,
    POS_Y,
    SAIL_STATE,
    TRUE_WIND,
    VEL_X,
    VEL_Y,
    YAW,
    YAW_TIMECONSTANT,
    actor_dynamics,
)
from smc_yaw_controller import EventTriggeredYawSMC, YawSMC

PAPER_WINDS = (
    (-45.0, 720.0),
    (-135.0, 1400.0),
)
MPC_CTE_RMS = {-45.0: 11.13, -135.0: 6.28}
CONTROLLERS = ("riccati", "mrac", "smc", "et_smc")
TrueWind = namedtuple("TrueWind", "x, y, strength, direction")


def _make_controller(kind: str, sample_time: float, args):
    kind = kind.lower()
    max_rudder = 85.0 * pi / 180.0
    if kind == "riccati":
        ctrl = heading_controller(sample_time, max_rudder_angle=max_rudder)
        ctrl.calculate_controller_params(
            YAW_TIMECONSTANT,
            Q=diag([1e-1, 100.0, 25.0]) * 0.001,
            r=ones((1, 1)) * 1000.0,
        )
        return ctrl
    if kind == "mrac":
        ctrl = MRACHeadingController(sample_time, max_rudder_angle=max_rudder)
        ctrl.calculate_controller_params(YAW_TIMECONSTANT)
        return ctrl
    if kind == "smc":
        return YawSMC(sample_time, max_rudder_angle=max_rudder)
    if kind == "et_smc":
        return EventTriggeredYawSMC(
            sample_time,
            sigma=float(args.et_sigma),
            t_max=float(args.et_tmax),
            max_rudder_angle=max_rudder,
        )
    raise ValueError("unknown controller %r" % kind)


def _predefined_sail(n_steps: int, sample_time: float) -> np.ndarray:
    arr = ones(n_steps + 1, dtype=float)
    st = float(sample_time)
    arr[: int(30 / st)] = 48 * pi / 180
    arr[int(30 / st) : int(50 / st)] = 48 * pi / 180
    arr[int(58 / st) :] = 41 * pi / 180
    return arr


def rollout(kind: str, *, path_id: int, wind_deg: float, episode_seconds: float, args) -> dict:
    sample_time = 0.1
    sail_sampletime = 0.5
    n_steps = int(float(episode_seconds) / sample_time)
    n_states = 14 if actor_dynamics else 12

    traj, _, _ = generate_global_trajectory(path_selected=path_id, N=DEFAULT_TRAJ_POINTS)
    traj = downsample_trajectory(np.asarray(traj, dtype=float)[:, :2], MAX_CONTROL_TRAJ_POINTS)

    wd = math.radians(float(wind_deg))
    ws = 5.0
    wind = TrueWind(ws * math.cos(wd), ws * math.sin(wd), ws, wd)
    environment = build_run_py_environment()
    environment[TRUE_WIND] = wind

    x0 = zeros(n_states)
    x0[POS_X] = float(traj[0, 0])
    x0[POS_Y] = float(traj[0, 1])
    dx = float(traj[1, 0]) - x0[POS_X]
    dy = float(traj[1, 1]) - x0[POS_Y]
    if math.hypot(dx, dy) > 1e-6:
        x0[YAW] = math.atan2(dy, dx)
    if actor_dynamics:
        x0[SAIL_STATE] = 48 * pi / 180

    x, t, r, sail, ref_heading = run_mod.init_data_arrays(n_states, n_steps, x0)
    integrator, _ = run_mod.init_integrator(x0, sample_time)
    ctrl = _make_controller(kind, sample_time, args)
    if hasattr(ctrl, "reset_event_stats"):
        ctrl.reset_event_stats()

    predefined = None
    if args.sail_mode == "schedule":
        predefined = _predefined_sail(n_steps, sample_time)

    gust_gen, reset_interval = create_gust_generator()
    ref_points = zeros((n_steps + 1, 2))

    x, t, *_rest = run_mod.simulate(
        n_steps,
        x,
        t,
        r,
        sail,
        environment,
        ctrl,
        integrator,
        sample_time,
        sail_sampletime,
        traj,
        wind,
        predefined,
        gust_gen,
        reset_interval,
        False,
        None,  # no MPC
        ref_heading,
        ref_points,
    )

    geom = prepare_polyline_geometry(traj, infer_polyline_closed(traj))
    perim = max(geom.perim, 1e-6)
    xs = np.asarray(x[POS_X, :], dtype=float)
    ys = np.asarray(x[POS_Y, :], dtype=float)
    cts = []
    s_max = 0.0
    for i in range(xs.shape[0]):
        s_near, _, _ = project_point_on_polyline_geom(geom, float(xs[i]), float(ys[i]))
        nx, ny, _ = point_at_arc_length_geom(geom, s_near)
        cts.append(math.hypot(float(xs[i]) - nx, float(ys[i]) - ny))
        s_max = max(s_max, float(s_near))
    ct = np.asarray(cts, dtype=float)
    update_rate = float(getattr(ctrl, "update_rate", 1.0))
    n_updates = int(getattr(ctrl, "n_updates", xs.shape[0]))
    return dict(
        controller=kind,
        wind_deg=float(wind_deg),
        episode_seconds=float(episode_seconds),
        sail_mode=str(args.sail_mode),
        lap_progress=float(s_max / perim),
        mean_ct=float(np.mean(ct)) if ct.size else float("nan"),
        cte_rms=float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
        mpc_cte_rms=float(MPC_CTE_RMS.get(wind_deg, float("nan"))),
        update_rate=update_rate,
        n_updates=n_updates,
        steps=int(xs.shape[0]),
        xs=xs.tolist(),
        ys=ys.tolist(),
        traj=traj,
    )


def _plot(rollout_d: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    traj = rollout_d["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.5, lw=1, label="reference")
    ax.plot(rollout_d["xs"], rollout_d["ys"], "b-", lw=1.2, label=rollout_d["controller"])
    if rollout_d["xs"]:
        ax.scatter(rollout_d["xs"][0], rollout_d["ys"][0], c="g", s=30)
        ax.scatter(rollout_d["xs"][-1], rollout_d["ys"][-1], c="r", s=30)
    ax.set_aspect("equal")
    ax.set_title(
        "%s  wind %.0f°  sail=%s\nprogress %.0f%%  CTE RMS %.1f m (MPC %.1f m)  upd %.0f%%"
        % (
            rollout_d["controller"],
            rollout_d["wind_deg"],
            rollout_d["sail_mode"],
            100.0 * rollout_d["lap_progress"],
            rollout_d["cte_rms"],
            rollout_d["mpc_cte_rms"],
            100.0 * rollout_d["update_rate"],
        )
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument(
        "--controllers",
        type=str,
        default="riccati,mrac,smc,et_smc",
        help="Comma-separated: " + ",".join(CONTROLLERS),
    )
    p.add_argument("--wind-deg", type=float, default=None)
    p.add_argument("--episode-seconds", type=float, default=None)
    p.add_argument("--save-dir", type=str, default="research/path1_phase_c")
    p.add_argument("--et-sigma", type=float, default=0.2)
    p.add_argument("--et-tmax", type=float, default=1.0)
    p.add_argument(
        "--sail-mode",
        type=str,
        default="schedule",
        choices=("schedule", "apparent_wind"),
        help="schedule = table-MPC sail (default); apparent_wind = AW mapping",
    )
    args = p.parse_args()

    kinds = [k.strip() for k in args.controllers.split(",") if k.strip()]
    for k in kinds:
        if k not in CONTROLLERS:
            print("unknown controller:", k, file=sys.stderr)
            sys.exit(2)

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    winds = PAPER_WINDS
    if args.wind_deg is not None:
        default_t = dict(PAPER_WINDS).get(float(args.wind_deg), 720.0)
        winds = ((float(args.wind_deg), float(args.episode_seconds or default_t)),)
    elif args.episode_seconds is not None:
        winds = tuple((w, float(args.episode_seconds)) for w, _ in PAPER_WINDS)

    summary = []
    for kind in kinds:
        print("\n=== %s (sail=%s) ===" % (kind, args.sail_mode), flush=True)
        for wind_deg, ep_s in winds:
            print("  running wind=%.0f°  T=%.0fs ..." % (wind_deg, ep_s), flush=True)
            r = rollout(
                kind,
                path_id=args.path_id,
                wind_deg=wind_deg,
                episode_seconds=ep_s,
                args=args,
            )
            print(
                "  wind=%5.0f°  lap=%5.1f%%  cte_rms=%6.2fm  (MPC %.2fm)  upd=%5.1f%%"
                % (
                    r["wind_deg"],
                    100.0 * r["lap_progress"],
                    r["cte_rms"],
                    r["mpc_cte_rms"],
                    100.0 * r["update_rate"],
                ),
                flush=True,
            )
            plot_path = plot_dir / ("%s_wind_%d.png" % (kind, int(wind_deg)))
            _plot(r, plot_path)
            summary.append(
                {
                    "controller": kind,
                    "wind_deg": r["wind_deg"],
                    "episode_seconds": r["episode_seconds"],
                    "sail_mode": r["sail_mode"],
                    "lap_progress": r["lap_progress"],
                    "mean_ct": r["mean_ct"],
                    "cte_rms": r["cte_rms"],
                    "mpc_cte_rms": r["mpc_cte_rms"],
                    "update_rate": r["update_rate"],
                    "n_updates": r["n_updates"],
                    "steps": r["steps"],
                    "plot": str(plot_path),
                }
            )

    out_json = save_dir / "results.json"
    out_json.write_text(json.dumps({"results": summary}, indent=2) + "\n")
    print("\n--- summary ---")
    for row in summary:
        print(
            "  %-8s wind %5.0f°  lap %5.1f%%  CTE %6.2f m  upd %5.1f%%"
            % (
                row["controller"],
                row["wind_deg"],
                100.0 * row["lap_progress"],
                row["cte_rms"],
                100.0 * row["update_rate"],
            )
        )
    print("wrote", out_json)
    print("plots ->", plot_dir)


if __name__ == "__main__":
    main()
