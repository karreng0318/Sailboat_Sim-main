#!/usr/bin/env python3
"""Compare classical spline→MPC stack vs baseline zero-plan waypoint MPC.

Goal: with global checkpoints every 10–50 m and a path-hugging local spline,
``xy_only`` tracking should reproduce baseline path-following behavior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_py_physics import DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_rl_planner_mpc_env import SailboatRLPlannerMPCEnv
from sailboat_spline_state_mpc_env import SailboatSplineStateMPCEnv
import simulation as sim_module


def _baseline_env(wind_deg: float, ep_s: float) -> SailboatRLPlannerMPCEnv:
    return SailboatRLPlannerMPCEnv(
        path_id=1,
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
        plan_period=5.0,
        n_waypoints=4,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _spline_env(
    wind_deg: float, ep_s: float, spacing_m: float, xy_only: bool
) -> SailboatSplineStateMPCEnv:
    return SailboatSplineStateMPCEnv(
        path_id=1,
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
        spacing_m=spacing_m,
        n_local_points=5,  # start+4 like FOLLOW (n_waypoints=4 → 5 pts)
        lookahead_m=100.0,
        plan_period=5.0,
        xy_only_ref=xy_only,
        baseline_like_local=True,
        blend_boat=False,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _rollout_baseline(wind_deg: float, ep_s: float) -> dict:
    env = _baseline_env(wind_deg, ep_s)
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    xs, ys, cts = [], [], []
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(zero)
        xs.append(float(env._integrator.y[sim_module.POS_X]))
        ys.append(float(env._integrator.y[sim_module.POS_Y]))
        cts.append(float(info["cross_track"]))
        done = bool(term or trunc)
    return dict(
        label="baseline_zero_plan",
        wind_deg=wind_deg,
        lap_progress=float(info["lap_progress"]),
        cte_rms=float(np.sqrt(np.mean(np.square(cts)))) if cts else float("nan"),
        mean_ct=float(np.mean(cts)) if cts else float("nan"),
        xs=xs,
        ys=ys,
        traj=traj,
        n_checkpoints=None,
        spacing_m=None,
    )


def _rollout_spline(wind_deg: float, ep_s: float, spacing_m: float, xy_only: bool) -> dict:
    env = _spline_env(wind_deg, ep_s, spacing_m, xy_only)
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    n_cp = int(info["n_checkpoints"])
    xs, ys, cts = [], [], []
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(None)
        xs.extend(info.get("xs", []))
        ys.extend(info.get("ys", []))
        cts.append(float(info["cross_track"]))
        done = bool(term or trunc)
    label = "spline_xy" if xy_only else "spline_full"
    return dict(
        label=label,
        wind_deg=wind_deg,
        lap_progress=float(info["lap_progress"]),
        cte_rms=float(np.sqrt(np.mean(np.square(cts)))) if cts else float("nan"),
        mean_ct=float(np.mean(cts)) if cts else float("nan"),
        xs=xs,
        ys=ys,
        traj=traj,
        n_checkpoints=n_cp,
        spacing_m=spacing_m,
        checkpoints=env._checkpoints.copy() if env._checkpoints is not None else None,
        local_traj=info.get("local_traj"),
    )


def _plot(results: list[dict], out: Path, wind_deg: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    traj = results[0]["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="reference")
    colors = {"baseline_zero_plan": "#1b9e77", "spline_xy": "#d95f02", "spline_full": "#7570b3"}
    for r in results:
        ax.plot(
            r["xs"],
            r["ys"],
            "-",
            color=colors.get(r["label"], "#333"),
            lw=1.5,
            alpha=0.85,
            label="%s  prog=%.0f%% CTE=%.1fm"
            % (r["label"], 100 * r["lap_progress"], r["cte_rms"]),
        )
    # Show global checkpoints from spline run if present.
    for r in results:
        cps = r.get("checkpoints")
        if cps is not None:
            ax.scatter(cps[:, 0], cps[:, 1], s=8, c="#444", alpha=0.35, zorder=3)
            break
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title("Spline hierarchy vs baseline  wind %.0f°" % wind_deg)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wind-deg", type=float, default=-45.0)
    p.add_argument("--episode-seconds", type=float, default=180.0)
    p.add_argument("--spacing-m", type=float, default=25.0)
    p.add_argument("--out-dir", type=str, default="research/path1_spline_state_mpc")
    p.add_argument("--skip-full", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print("=== baseline_zero_plan ===", flush=True)
    r0 = _rollout_baseline(args.wind_deg, args.episode_seconds)
    print(
        "  progress %.1f%%  cte_rms=%.2fm" % (100 * r0["lap_progress"], r0["cte_rms"]),
        flush=True,
    )
    results.append(r0)

    print("=== spline_xy spacing=%.1fm ===" % args.spacing_m, flush=True)
    r1 = _rollout_spline(args.wind_deg, args.episode_seconds, args.spacing_m, True)
    print(
        "  progress %.1f%%  cte_rms=%.2fm  n_cp=%s"
        % (100 * r1["lap_progress"], r1["cte_rms"], r1["n_checkpoints"]),
        flush=True,
    )
    results.append(r1)

    if not args.skip_full:
        print("=== spline_full spacing=%.1fm ===" % args.spacing_m, flush=True)
        r2 = _rollout_spline(args.wind_deg, args.episode_seconds, args.spacing_m, False)
        print(
            "  progress %.1f%%  cte_rms=%.2fm  n_cp=%s"
            % (100 * r2["lap_progress"], r2["cte_rms"], r2["n_checkpoints"]),
            flush=True,
        )
        results.append(r2)

    # Match check vs baseline.
    d_prog = abs(r1["lap_progress"] - r0["lap_progress"])
    d_cte = abs(r1["cte_rms"] - r0["cte_rms"])
    match = d_prog < 0.05 and d_cte < 5.0
    print(
        "MATCH xy_only vs baseline: %s  (|dprog|=%.3f |dcte|=%.2fm)"
        % ("YES" if match else "NO", d_prog, d_cte),
        flush=True,
    )

    plot = out_dir / ("compare_wind_%d.png" % int(args.wind_deg))
    _plot(results, plot, args.wind_deg)
    summary = {
        "match_xy_only": bool(match),
        "d_progress": float(d_prog),
        "d_cte_rms": float(d_cte),
        "results": [
            {
                "label": r["label"],
                "wind_deg": r["wind_deg"],
                "lap_progress": r["lap_progress"],
                "cte_rms": r["cte_rms"],
                "mean_ct": r["mean_ct"],
                "n_checkpoints": r["n_checkpoints"],
                "spacing_m": r["spacing_m"],
            }
            for r in results
        ],
        "plot": str(plot),
    }
    (out_dir / ("results_w%d.json" % int(args.wind_deg))).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
