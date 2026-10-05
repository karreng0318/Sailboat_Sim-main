#!/usr/bin/env python3
"""Eval RL maneuver waypoints vs FOLLOW (zero-lateral) ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from run_py_physics import DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_rl_maneuver_waypoint_env import SailboatRLManeuverWaypointEnv


PATH_NAMES = {
    1: "path1_bspline",
    2: "path2_bspline",
    3: "path3_straight",
    4: "path4_long",
    7: "s_curve",
    8: "gentle_s",
    9: "moderate_s",
    10: "wide_s",
    11: "wander_spline",
    12: "gentle_c",
    13: "l_corner",
}


def _make_env(
    wind_deg: float,
    ep_s: float,
    n_wp: int,
    max_lat: float,
    max_range: float = 55.0,
    path_id: int = 1,
    sail_mode: str = "schedule",
    ds_min_m: float = 12.0,
    ds_max_m: float = 35.0,
    lookahead_m: tuple[float, ...] = (80.0, 150.0),
    rudder_law: str = "mpc",
    smc_lambda: float = 0.3,
    smc_k: float = 0.20,
    smc_phi: float = 0.30,
    smc_ff_gain: float = 1.0,
    smc_cascade: bool = False,
    smc_lambda_y: float = 0.015,
    smc_lookahead_s: float = 30.0,
    smc_lookahead_m: float | None = None,
    smc_lookahead_min_m: float = 80.0,
    smc_lookahead_maneuver_m: float | None = 20.0,
    smc_n_points: int = 5,
    smc_point_ds_m: float = 50.0,
    smc_max_heading_offset_deg: float = 45.0,
    smc_no_go_clamp: bool = True,
    smc_tack_corridor_m: float = 40.0,
    gate_unlock_hold_decisions: int = 8,
    smc_action_mode: str = "laterals",
    smc_tack_dwell_decisions: int = 8,
    corridor_lat_m: float = 18.0,
    max_dlat_per_wp_m: float = 8.0,
    et_smc_sigma: float = 0.08,
    et_smc_tmax: float = 0.5,
):
    return SailboatRLManeuverWaypointEnv(
        path_id=int(path_id),
        episode_seconds=ep_s,
        randomize_wind=False,
        wind_directions_deg=(wind_deg,),
        terminate_on_off_track=False,
        terminate_on_stall=False,
        match_run_py=True,
        fast_integrator=False,
        traj_points=DEFAULT_TRAJ_POINTS,
        max_traj_points=MAX_CONTROL_TRAJ_POINTS,
        curriculum_segment_m=None,
        n_waypoints=n_wp,
        n_local_points=10,
        plan_period=5.0,
        ds_min_m=float(ds_min_m),
        ds_max_m=float(ds_max_m),
        max_lat_m=max_lat,
        max_target_range_m=max_range,
        lookahead_m=tuple(lookahead_m),
        run_py_fidelity=True,
        use_predefined_sail=(str(sail_mode) == "schedule"),
        sail_mode=str(sail_mode),
        rudder_law=str(rudder_law),
        smc_lambda=float(smc_lambda),
        smc_k=float(smc_k),
        smc_phi=float(smc_phi),
        smc_ff_gain=float(smc_ff_gain),
        smc_cascade=bool(smc_cascade),
        smc_lambda_y=float(smc_lambda_y),
        smc_consistent_surface=True,
        smc_lookahead_s=float(smc_lookahead_s),
        smc_lookahead_m=smc_lookahead_m,
        smc_lookahead_min_m=float(smc_lookahead_min_m),
        smc_lookahead_maneuver_m=smc_lookahead_maneuver_m,
        smc_n_points=int(smc_n_points),
        smc_point_ds_m=float(smc_point_ds_m),
        smc_max_heading_offset_deg=float(smc_max_heading_offset_deg),
        smc_no_go_clamp=bool(smc_no_go_clamp),
        smc_tack_corridor_m=float(smc_tack_corridor_m),
        gate_unlock_hold_decisions=int(gate_unlock_hold_decisions),
        smc_action_mode=str(smc_action_mode),
        smc_tack_dwell_decisions=int(smc_tack_dwell_decisions),
        corridor_lat_m=float(corridor_lat_m),
        max_dlat_per_wp_m=float(max_dlat_per_wp_m),
        et_smc_sigma=float(et_smc_sigma),
        et_smc_tmax=float(et_smc_tmax),
    )


def _rollout(
    mode,
    wind,
    ep_s,
    n_wp,
    max_lat,
    model,
    obs_rms,
    max_range=55.0,
    path_id: int = 1,
    sail_mode: str = "schedule",
    ds_min_m: float = 12.0,
    ds_max_m: float = 35.0,
    lookahead_m: tuple[float, ...] = (80.0, 150.0),
    rudder_law: str = "mpc",
    smc_lambda: float = 0.3,
    smc_k: float = 0.20,
    smc_phi: float = 0.30,
    smc_ff_gain: float = 1.0,
    smc_cascade: bool = False,
    smc_lambda_y: float = 0.015,
    smc_lookahead_s: float = 30.0,
    smc_lookahead_m=None,
    smc_lookahead_min_m: float = 80.0,
    smc_lookahead_maneuver_m: float | None = 20.0,
    smc_n_points: int = 5,
    smc_point_ds_m: float = 50.0,
    smc_max_heading_offset_deg: float = 45.0,
    smc_no_go_clamp: bool = True,
    smc_tack_corridor_m: float = 40.0,
    gate_unlock_hold_decisions: int = 8,
    smc_action_mode: str = "laterals",
    smc_tack_dwell_decisions: int = 8,
    corridor_lat_m: float = 18.0,
    max_dlat_per_wp_m: float = 8.0,
    et_smc_sigma: float = 0.08,
    et_smc_tmax: float = 0.5,
):
    env = _make_env(
        wind,
        ep_s,
        n_wp,
        max_lat,
        max_range,
        path_id=path_id,
        sail_mode=sail_mode,
        ds_min_m=ds_min_m,
        ds_max_m=ds_max_m,
        lookahead_m=lookahead_m,
        rudder_law=rudder_law,
        smc_lambda=smc_lambda,
        smc_k=smc_k,
        smc_phi=smc_phi,
        smc_ff_gain=smc_ff_gain,
        smc_cascade=smc_cascade,
        smc_lambda_y=smc_lambda_y,
        smc_lookahead_s=smc_lookahead_s,
        smc_lookahead_m=smc_lookahead_m,
        smc_lookahead_min_m=smc_lookahead_min_m,
        smc_lookahead_maneuver_m=smc_lookahead_maneuver_m,
        smc_n_points=smc_n_points,
        smc_point_ds_m=smc_point_ds_m,
        smc_max_heading_offset_deg=smc_max_heading_offset_deg,
        smc_no_go_clamp=smc_no_go_clamp,
        smc_tack_corridor_m=smc_tack_corridor_m,
        gate_unlock_hold_decisions=gate_unlock_hold_decisions,
        smc_action_mode=smc_action_mode,
        smc_tack_dwell_decisions=smc_tack_dwell_decisions,
        corridor_lat_m=corridor_lat_m,
        max_dlat_per_wp_m=max_dlat_per_wp_m,
        et_smc_sigma=et_smc_sigma,
        et_smc_tmax=et_smc_tmax,
    )
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    follow = env.zero_action()
    xs, ys, cts, lats = [], [], [], []
    rudder_cmds, rudder_meas = [], []
    plans, splines, boat_at_plan = [], [], []
    dt = float(getattr(env, "sample_time", 0.1))

    def _norm(o):
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(
            np.float32
        )

    obs_n = _norm(obs) if mode != "follow" else None
    done = False
    finished = False
    while not done:
        if mode == "follow":
            a = follow
        else:
            a, _ = model.predict(obs_n, deterministic=True)
            a = np.asarray(a, dtype=np.float32).reshape(-1)
            if mode == "policy_nolat":
                a = a.copy()
                if a.size == 2 * int(n_wp):
                    a[1::2] = 0.0
                else:
                    a[:] = 0.0
            elif mode == "policy_nods":
                a = a.copy()
                if a.size == 2 * int(n_wp):
                    a[0::2] = 0.0
        obs, _, term, trunc, info = env.step(a)
        xs.extend(info.get("xs", []))
        ys.extend(info.get("ys", []))
        # Ignore post-lap CTE (boat often coasts past path end → inflated RMS).
        lap = float(info.get("lap_progress", 0.0))
        if not finished:
            rudder_cmds.extend(info.get("rudder_cmds", []))
            rudder_meas.extend(info.get("rudder_meas", []))
            cts.append(float(info["cross_track"]))
            lats.append(float(info["mean_abs_lat"]))
            if info.get("plan_xy") is not None:
                plans.append(np.asarray(info["plan_xy"], dtype=float))
            if info.get("local_traj") is not None:
                splines.append(np.asarray(info["local_traj"], dtype=float))
                if xs and ys:
                    boat_at_plan.append((xs[-1], ys[-1]))
                else:
                    boat_at_plan.append((float("nan"), float("nan")))
        if lap >= 1.0:
            finished = True
        done = bool(term or trunc) or finished
        if mode != "follow":
            obs_n = _norm(obs)

    return dict(
        label=mode,
        path_id=int(path_id),
        path_name=PATH_NAMES.get(int(path_id), "path%d" % int(path_id)),
        wind_deg=wind,
        lap_progress=float(info["lap_progress"]),
        cte_rms=float(np.sqrt(np.mean(np.square(cts)))) if cts else float("nan"),
        mean_ct=float(np.mean(cts)) if cts else float("nan"),
        mean_abs_lat=float(np.mean(lats)) if lats else float("nan"),
        xs=xs,
        ys=ys,
        rudder_cmds=rudder_cmds,
        rudder_meas=rudder_meas,
        dt=dt,
        traj=traj,
        plans=plans,
        splines=splines,
        boat_at_plan=boat_at_plan,
    )


def _plan_indices(n: int, k: int = 8) -> list[int]:
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def _plot(r: dict, out: Path) -> None:
    """Full episode: boat path + rudder command time series."""
    fig, (ax, ax_r) = plt.subplots(
        2, 1, figsize=(8.5, 9.0), gridspec_kw={"height_ratios": [2.4, 1.0]}
    )
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="global reference")
    ax.plot(r["xs"], r["ys"], "-", color="#d95f02", lw=1.6, alpha=0.9, label="boat")

    idxs = _plan_indices(len(r["splines"]), k=8)
    for j, i in enumerate(idxs):
        sp = r["splines"][i]
        pxy = r["plans"][i] if i < len(r["plans"]) else None
        alpha = 0.25 + 0.55 * (j / max(len(idxs) - 1, 1))
        ax.plot(
            sp[:, 0],
            sp[:, 1],
            "-",
            color="#1b9e77",
            lw=1.8,
            alpha=alpha,
            zorder=3,
        )
        if pxy is not None:
            ax.plot(
                pxy[:, 0],
                pxy[:, 1],
                "o",
                color="#7570b3",
                ms=4,
                alpha=alpha,
                zorder=4,
            )
            ax.plot(
                pxy[:, 0],
                pxy[:, 1],
                ":",
                color="#7570b3",
                lw=0.7,
                alpha=0.35 * alpha,
                zorder=2,
            )

    ax.plot([], [], "-", color="#1b9e77", lw=1.8, label="spline → MPC")
    ax.plot([], [], "o", color="#7570b3", ms=4, label="RL waypoints")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "path %d (%s)  %s  wind %.0f°\nprogress %.0f%%  CTE_rms %.1fm  |cmd| %.1f"
        % (
            r.get("path_id", 1),
            r.get("path_name", ""),
            r["label"],
            r["wind_deg"],
            100 * r["lap_progress"],
            r["cte_rms"],
            r["mean_abs_lat"],
        )
    )
    ax.legend(fontsize=7, loc="best")

    cmds = np.asarray(r.get("rudder_cmds", []), dtype=float)
    meas = np.asarray(r.get("rudder_meas", []), dtype=float)
    dt = float(r.get("dt", 0.1))
    if cmds.size:
        t = dt * np.arange(cmds.size)
        ax_r.plot(t, np.degrees(cmds), "-", color="#377eb8", lw=1.2, label="rudder cmd")
        if meas.size == cmds.size and float(np.max(np.abs(meas - cmds))) > 1e-4:
            ax_r.plot(
                t, np.degrees(meas), "-", color="#e41a1c", lw=0.9, alpha=0.75, label="rudder plant"
            )
        lim = 35.0
        ax_r.axhline(lim, color="k", ls=":", lw=0.8, alpha=0.4)
        ax_r.axhline(-lim, color="k", ls=":", lw=0.8, alpha=0.4)
        ax_r.set_ylabel("rudder [deg]")
        ax_r.set_xlabel("time [s]")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(fontsize=7, loc="best")
        sat = float(np.mean(np.abs(np.degrees(cmds)) >= lim - 0.5))
        ax_r.set_title(
            "rudder command  mean|δ|=%.1f°  sat≥±35°: %.0f%%"
            % (float(np.mean(np.abs(np.degrees(cmds)))), 100.0 * sat)
        )
    else:
        ax_r.text(0.5, 0.5, "no rudder log", ha="center", va="center", transform=ax_r.transAxes)
        ax_r.set_axis_off()

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _plot_plan_snapshots(r: dict, out: Path, n_panels: int = 6) -> None:
    """Zoom panels: what MPC saw at successive replans (diagnose RL vs tracker)."""
    idxs = _plan_indices(len(r["splines"]), k=n_panels)
    if not idxs:
        return
    ncols = 3
    nrows = int(np.ceil(len(idxs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.4 * nrows), squeeze=False)
    traj = r["traj"]
    boat_xy = np.column_stack([r["xs"], r["ys"]]) if r["xs"] else np.zeros((0, 2))

    for ax in axes.ravel():
        ax.set_visible(False)

    for panel, i in enumerate(idxs):
        ax = axes[panel // ncols][panel % ncols]
        ax.set_visible(True)
        sp = r["splines"][i]
        pxy = r["plans"][i] if i < len(r["plans"]) else None
        ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.25, lw=0.8)
        # Boat path near this replan (± window in samples).
        if boat_xy.shape[0] > 0:
            # Approximate decision index → boat sample index.
            frac = i / max(len(r["splines"]) - 1, 1)
            mid = int(frac * (boat_xy.shape[0] - 1))
            lo = max(0, mid - 400)
            hi = min(boat_xy.shape[0], mid + 400)
            ax.plot(
                boat_xy[lo:hi, 0],
                boat_xy[lo:hi, 1],
                "-",
                color="#d95f02",
                lw=1.2,
                alpha=0.85,
            )
            ax.plot(boat_xy[mid, 0], boat_xy[mid, 1], "s", color="#d95f02", ms=5)
        ax.plot(sp[:, 0], sp[:, 1], "-", color="#1b9e77", lw=2.2, label="spline→MPC")
        ax.plot(sp[:, 0], sp[:, 1], ".", color="#1b9e77", ms=5)
        if pxy is not None:
            ax.plot(pxy[:, 0], pxy[:, 1], "o", color="#7570b3", ms=6, label="RL WPs")
        # Zoom around the local plan.
        pts = [sp[:, :2]]
        if pxy is not None:
            pts.append(pxy)
        cloud = np.vstack(pts)
        pad = 40.0
        ax.set_xlim(cloud[:, 0].min() - pad, cloud[:, 0].max() + pad)
        ax.set_ylim(cloud[:, 1].min() - pad, cloud[:, 1].max() + pad)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_title("replan %d / %d" % (i + 1, len(r["splines"])), fontsize=9)
        if panel == 0:
            ax.legend(fontsize=6, loc="best")

    fig.suptitle(
        "path %d  %s wind %.0f° — local plan snapshots (green = MPC reference)"
        % (r.get("path_id", 1), r["label"], r["wind_deg"]),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_maneuver_wp_w135")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vecnorm-path", type=str, default=None)
    p.add_argument("--winds", type=str, default="-135,-45")
    p.add_argument(
        "--paths",
        type=str,
        default="1",
        help="Comma-separated path ids from generate_global_traj (1–4, 7–13)",
    )
    p.add_argument(
        "--plot-dir",
        type=str,
        default=None,
        help="Override plot/results directory (default: <save-dir>/maneuver_wp_eval)",
    )
    p.add_argument("--episode-seconds", type=float, default=1400.0)
    p.add_argument("--n-waypoints", type=int, default=2)
    p.add_argument("--max-lat-m", type=float, default=25.0)
    p.add_argument("--ds-min-m", type=float, default=12.0)
    p.add_argument("--ds-max-m", type=float, default=35.0)
    p.add_argument("--max-target-range-m", type=float, default=55.0)
    p.add_argument(
        "--lookahead-m",
        type=str,
        default="80,150",
        help="Comma-separated arc distances (m) for upcoming path vs wind",
    )
    p.add_argument("--skip-policy", action="store_true")
    p.add_argument(
        "--modes",
        type=str,
        default="follow,policy",
        help="Comma-separated: follow, policy, policy_nolat, policy_nods",
    )
    p.add_argument(
        "--no-plan-snapshots",
        action="store_true",
        help="Skip zoomed replan snapshot plots (faster multi-path sweeps)",
    )
    sail = p.add_mutually_exclusive_group()
    sail.add_argument(
        "--schedule-sail", dest="sail_mode", action="store_const", const="schedule"
    )
    sail.add_argument(
        "--apparent-wind-sail",
        dest="sail_mode",
        action="store_const",
        const="apparent_wind",
    )
    sail.add_argument(
        "--aw-lut-sail", dest="sail_mode", action="store_const", const="aw_lut"
    )
    p.add_argument(
        "--rudder-law",
        type=str,
        default="mpc",
        choices=("mpc", "smc", "et_smc"),
        help="Inner rudder tracker: LinearMPC, continuous YawSMC, or event-triggered YawSMC",
    )
    p.add_argument("--smc-lambda", type=float, default=0.3)
    p.add_argument("--smc-k", type=float, default=0.20)
    p.add_argument("--smc-phi", type=float, default=0.30)
    p.add_argument(
        "--smc-ff-gain",
        type=float,
        default=1.0,
        help="scale on model-inversion feedforward (ψ̈d−fr)/gr; 1=full FF+SMC, 0=SMC only",
    )
    p.add_argument(
        "--smc-cascade",
        action="store_true",
        help="cascaded 2nd-order SMC: e_y,e_ψ → r_d → yaw-rate surface",
    )
    p.add_argument(
        "--smc-lambda-y",
        type=float,
        default=0.015,
        help="CTE → yaw-rate gain in cascade mode [rad/s per m]",
    )
    p.add_argument("--smc-lookahead-s", type=float, default=30.0)
    p.add_argument("--smc-lookahead-m", type=float, default=None)
    p.add_argument("--smc-lookahead-min-m", type=float, default=80.0)
    p.add_argument("--smc-lookahead-maneuver-m", type=float, default=20.0)
    p.add_argument("--smc-n-points", type=int, default=5)
    p.add_argument("--smc-point-ds-m", type=float, default=50.0)
    p.add_argument("--corridor-lat-m", type=float, default=18.0)
    p.add_argument("--max-dlat-per-wp-m", type=float, default=8.0)
    p.add_argument("--smc-max-heading-offset-deg", type=float, default=45.0)
    p.add_argument(
        "--smc-no-go-clamp",
        action="store_true",
        default=True,
        help="hold psi_d on the close-hauled limit instead of inside the no-go",
    )
    p.add_argument("--no-smc-no-go-clamp", dest="smc_no_go_clamp", action="store_false")
    p.add_argument("--smc-tack-corridor-m", type=float, default=40.0)
    p.add_argument("--gate-unlock-hold", type=int, default=8)
    p.add_argument(
        "--smc-action-mode",
        choices=("laterals", "tack", "maneuver", "waypoints"),
        default="laterals",
    )
    p.add_argument("--smc-tack-dwell", type=int, default=8)
    p.add_argument("--et-smc-sigma", type=float, default=0.08)
    p.add_argument("--et-smc-tmax", type=float, default=0.5)
    p.set_defaults(sail_mode="schedule")
    args = p.parse_args()
    if args.smc_lookahead_maneuver_m is not None and float(args.smc_lookahead_maneuver_m) <= 0.0:
        args.smc_lookahead_maneuver_m = None
    args.lookahead_m = tuple(
        float(x.strip()) for x in str(args.lookahead_m).split(",") if x.strip()
    ) or (80.0, 150.0)

    save_dir = Path(args.save_dir)
    plot_dir = Path(args.plot_dir) if args.plot_dir else (save_dir / "maneuver_wp_eval")
    plot_dir.mkdir(parents=True, exist_ok=True)
    winds = [float(x.strip()) for x in args.winds.split(",") if x.strip()]
    paths = [int(x.strip()) for x in args.paths.split(",") if x.strip()] or [1]

    model = None
    obs_rms = None
    if not args.skip_policy:
        model_path = (
            Path(args.model_path) if args.model_path else save_dir / "best" / "best_model.zip"
        )
        vecnorm_path = (
            Path(args.vecnorm_path) if args.vecnorm_path else save_dir / "vecnormalize.pkl"
        )
        if model_path.exists() and vecnorm_path.exists():
            probe = DummyVecEnv(
                [
                    lambda: _make_env(
                        winds[0],
                        10.0,
                        args.n_waypoints,
                        args.max_lat_m,
                        args.max_target_range_m,
                        path_id=paths[0],
                        sail_mode=args.sail_mode,
                        ds_min_m=args.ds_min_m,
                        ds_max_m=args.ds_max_m,
                        lookahead_m=args.lookahead_m,
                        rudder_law=args.rudder_law,
                        smc_lambda=args.smc_lambda,
                        smc_k=args.smc_k,
                        smc_phi=args.smc_phi,
                        smc_ff_gain=args.smc_ff_gain,
                        smc_cascade=args.smc_cascade,
                        smc_lambda_y=args.smc_lambda_y,
                        smc_lookahead_s=args.smc_lookahead_s,
                        smc_lookahead_m=args.smc_lookahead_m,
                        smc_lookahead_min_m=args.smc_lookahead_min_m,
                        smc_lookahead_maneuver_m=args.smc_lookahead_maneuver_m,
                        smc_n_points=args.smc_n_points,
                        smc_point_ds_m=args.smc_point_ds_m,
                        smc_max_heading_offset_deg=args.smc_max_heading_offset_deg,
                        smc_no_go_clamp=args.smc_no_go_clamp,
                        smc_tack_corridor_m=args.smc_tack_corridor_m,
                        gate_unlock_hold_decisions=args.gate_unlock_hold,
                        smc_action_mode=args.smc_action_mode,
                        smc_tack_dwell_decisions=args.smc_tack_dwell,
                        corridor_lat_m=args.corridor_lat_m,
                        max_dlat_per_wp_m=args.max_dlat_per_wp_m,
                        et_smc_sigma=args.et_smc_sigma,
                        et_smc_tmax=args.et_smc_tmax,
                    )
                ]
            )
            vn = VecNormalize.load(str(vecnorm_path), probe)
            vn.training = False
            obs_rms = vn.obs_rms
            mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
            model = PPO.load(str(mp), device="cpu")
            print("loaded", model_path)
        else:
            print("policy missing; FOLLOW only")
            args.skip_policy = True

    results = []
    for path_id in paths:
        for wind in winds:
            ep = float(args.episode_seconds)
            # Reach winds finish path-1 faster; keep cap for open paths only.
            if abs(wind + 45.0) < 1e-6:
                ep = min(ep, 720.0)
            modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
            if args.skip_policy:
                modes = [m for m in modes if m == "follow"] or ["follow"]
            for mode in modes:
                pname = PATH_NAMES.get(path_id, "path%d" % path_id)
                print(
                    "=== path=%d (%s)  %s  wind=%.0f  rudder=%s ==="
                    % (path_id, pname, mode, wind, args.rudder_law),
                    flush=True,
                )
                r = _rollout(
                    mode,
                    wind,
                    ep,
                    args.n_waypoints,
                    args.max_lat_m,
                    model,
                    obs_rms,
                    args.max_target_range_m,
                    path_id=path_id,
                    sail_mode=args.sail_mode,
                    ds_min_m=args.ds_min_m,
                    ds_max_m=args.ds_max_m,
                    lookahead_m=args.lookahead_m,
                    rudder_law=args.rudder_law,
                    smc_lambda=args.smc_lambda,
                    smc_k=args.smc_k,
                    smc_phi=args.smc_phi,
                    smc_ff_gain=args.smc_ff_gain,
                    smc_cascade=args.smc_cascade,
                    smc_lambda_y=args.smc_lambda_y,
                    smc_lookahead_s=args.smc_lookahead_s,
                    smc_lookahead_m=args.smc_lookahead_m,
                    smc_lookahead_min_m=args.smc_lookahead_min_m,
                    smc_lookahead_maneuver_m=args.smc_lookahead_maneuver_m,
                    smc_n_points=args.smc_n_points,
                    smc_point_ds_m=args.smc_point_ds_m,
                    smc_max_heading_offset_deg=args.smc_max_heading_offset_deg,
                    smc_no_go_clamp=args.smc_no_go_clamp,
                    smc_tack_corridor_m=args.smc_tack_corridor_m,
                    gate_unlock_hold_decisions=args.gate_unlock_hold,
                    smc_action_mode=args.smc_action_mode,
                    smc_tack_dwell_decisions=args.smc_tack_dwell,
                    corridor_lat_m=args.corridor_lat_m,
                    max_dlat_per_wp_m=args.max_dlat_per_wp_m,
                    et_smc_sigma=args.et_smc_sigma,
                    et_smc_tmax=args.et_smc_tmax,
                )
                print(
                    "  progress %.1f%%  cte_rms=%.1fm  mean|lat|=%.1fm"
                    % (100 * r["lap_progress"], r["cte_rms"], r["mean_abs_lat"]),
                    flush=True,
                )
                stem = "path%d_%s_wind_%d" % (path_id, mode, int(wind))
                out = plot_dir / ("%s.png" % stem)
                _plot(r, out)
                out_snap = None
                if not args.no_plan_snapshots:
                    out_snap = plot_dir / ("%s_plans.png" % stem)
                    _plot_plan_snapshots(r, out_snap)
                    print("  wrote", out.name, "+", out_snap.name, flush=True)
                else:
                    print("  wrote", out.name, flush=True)
                results.append(
                    {
                        "label": mode,
                        "rudder_law": args.rudder_law,
                        "path_id": path_id,
                        "path_name": pname,
                        "wind_deg": r["wind_deg"],
                        "lap_progress": r["lap_progress"],
                        "cte_rms": r["cte_rms"],
                        "mean_ct": r["mean_ct"],
                        "mean_abs_lat": r["mean_abs_lat"],
                        "plot": str(out),
                        "plan_snapshots": str(out_snap) if out_snap else None,
                    }
                )

    out_json = plot_dir / "results.json"
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("wrote", out_json)
    _write_summary_table(results, plot_dir / "summary.txt")


def _write_summary_table(results: list[dict], out: Path) -> None:
    if not results:
        return
    lines = [
        "path  wind   mode            progress  cte_rms  |cmd|",
        "-" * 62,
    ]
    for r in results:
        lines.append(
            "%4d  %5.0f  %-14s  %6.1f%%  %7.1f  %5.1f"
            % (
                r["path_id"],
                r["wind_deg"],
                r["label"],
                100.0 * r["lap_progress"],
                r["cte_rms"],
                r["mean_abs_lat"],
            )
        )
    by_key = {}
    for r in results:
        by_key[(r["path_id"], r["wind_deg"], r["label"])] = r
    lines.append("")
    lines.append("policy − follow (negative CTE delta = RL better):")
    seen = sorted({(r["path_id"], r["wind_deg"]) for r in results})
    for path_id, wind in seen:
        f = by_key.get((path_id, wind, "follow"))
        pol = by_key.get((path_id, wind, "policy"))
        if f is None or pol is None:
            continue
        lines.append(
            "  path %d wind %.0f: d_progress=%+.1f%%  d_cte=%+.1fm  policy|lat|=%.1f"
            % (
                path_id,
                wind,
                100.0 * (pol["lap_progress"] - f["lap_progress"]),
                pol["cte_rms"] - f["cte_rms"],
                pol["mean_abs_lat"],
            )
        )
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    print(text, flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
