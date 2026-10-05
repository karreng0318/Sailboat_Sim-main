#!/usr/bin/env python3
"""Eval / visualize checkpoint-split RL planner vs zero-plan MPC."""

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
from sailboat_checkpoint_planner_mpc_env import SailboatCheckpointPlannerMPCEnv

COLORS = [
    "#1b9e77",
    "#d95f02",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#666666",
]


def _make_env(wind_deg: float, episode_seconds: float, n_checkpoints: int) -> SailboatCheckpointPlannerMPCEnv:
    return SailboatCheckpointPlannerMPCEnv(
        path_id=1,
        episode_seconds=episode_seconds,
        randomize_wind=False,
        wind_directions_deg=(wind_deg,),
        terminate_on_off_track=False,
        terminate_on_stall=False,
        match_run_py=True,
        fast_integrator=False,
        traj_points=DEFAULT_TRAJ_POINTS,
        max_traj_points=MAX_CONTROL_TRAJ_POINTS,
        curriculum_segment_m=None,
        n_checkpoints=n_checkpoints,
        capture_m=30.0,
        plan_period=5.0,
        n_waypoints=4,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _rollout(mode: str, wind_deg: float, ep_s: float, n_cp: int, model, obs_rms) -> dict:
    env = _make_env(wind_deg, ep_s, n_cp)
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    cps = np.asarray(info["checkpoints_xy"], dtype=float)
    zero = np.zeros(env.action_space.shape, dtype=np.float32)

    def _norm(o):
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(
            np.float32
        )

    obs_n = _norm(obs) if mode == "policy" else None
    done = False
    while not done:
        if mode == "zero_plan":
            a = zero
        else:
            a, _ = model.predict(obs_n, deterministic=True)
            a = np.asarray(a, dtype=np.float32).reshape(-1)
        obs, _, term, trunc, info = env.step(a)
        done = bool(term or trunc)
        if mode == "policy":
            obs_n = _norm(obs)

    return dict(
        label=mode,
        wind_deg=wind_deg,
        captures=int(info["captures_total"]),
        n_checkpoints=int(info["n_checkpoints"]),
        lap_progress=float(info["lap_progress"]),
        segment_stats=info.get("segment_stats", []),
        segment_paths=info.get("segment_paths", []),
        checkpoints_xy=cps,
        traj=traj,
    )


def _plot(r: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="reference")
    cps = r["checkpoints_xy"]
    for i, (cx, cy) in enumerate(cps):
        ax.scatter(cx, cy, c=COLORS[i % len(COLORS)], s=60, zorder=5, marker="s")
        ax.text(cx + 5, cy + 5, "CP%d" % i, fontsize=8, color=COLORS[i % len(COLORS)])

    for seg in r["segment_paths"]:
        xs, ys = seg["xs"], seg["ys"]
        if not xs:
            continue
        c = COLORS[int(seg["checkpoint_idx"]) % len(COLORS)]
        ax.plot(xs, ys, "-", color=c, lw=1.6, alpha=0.9)
        ax.plot(xs[0], ys[0], "o", color=c, ms=3)

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "%s  wind %.0f°\ncaptures %d/%d  progress %.0f%%"
        % (
            r["label"],
            r["wind_deg"],
            r["captures"],
            r["n_checkpoints"],
            100.0 * r["lap_progress"],
        )
    )
    # legend proxy
    for i in range(r["n_checkpoints"]):
        ax.plot([], [], color=COLORS[i % len(COLORS)], lw=2, label="→ CP%d" % i)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_cp_planner_mpc_w45")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vecnorm-path", type=str, default=None)
    p.add_argument("--wind-deg", type=float, default=-45.0)
    p.add_argument("--episode-seconds", type=float, default=720.0)
    p.add_argument("--n-checkpoints", type=int, default=6)
    p.add_argument("--skip-policy", action="store_true")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "checkpoint_eval"
    plot_dir.mkdir(parents=True, exist_ok=True)

    model = None
    obs_rms = None
    if not args.skip_policy:
        model_path = (
            Path(args.model_path)
            if args.model_path
            else save_dir / "best" / "best_model.zip"
        )
        vecnorm_path = (
            Path(args.vecnorm_path)
            if args.vecnorm_path
            else save_dir / "vecnormalize.pkl"
        )
        if model_path.exists() and vecnorm_path.exists():
            probe = DummyVecEnv(
                [lambda: _make_env(args.wind_deg, 10.0, args.n_checkpoints)]
            )
            vn = VecNormalize.load(str(vecnorm_path), probe)
            vn.training = False
            obs_rms = vn.obs_rms
            mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
            model = PPO.load(str(mp), device="cpu")
            print("loaded", model_path)
        else:
            print("policy missing; zero_plan only")
            args.skip_policy = True

    results = []
    modes = ["zero_plan"]
    if not args.skip_policy:
        modes.append("policy")

    for mode in modes:
        print("=== %s wind=%.0f ===" % (mode, args.wind_deg), flush=True)
        r = _rollout(
            mode,
            args.wind_deg,
            args.episode_seconds,
            args.n_checkpoints,
            model,
            obs_rms,
        )
        print(
            "  captures %d/%d  lap %.1f%%"
            % (r["captures"], r["n_checkpoints"], 100 * r["lap_progress"]),
            flush=True,
        )
        for s in r["segment_stats"]:
            print(
                "    CP%d  captured=%s  t=%.0fs  cte_rms=%.1fm"
                % (
                    s["checkpoint_idx"],
                    s["captured"],
                    s["duration_s"],
                    s["cte_rms"],
                ),
                flush=True,
            )
        out = plot_dir / ("%s_wind_%d.png" % (mode, int(args.wind_deg)))
        _plot(r, out)
        results.append(
            {
                "label": mode,
                "wind_deg": r["wind_deg"],
                "captures": r["captures"],
                "n_checkpoints": r["n_checkpoints"],
                "lap_progress": r["lap_progress"],
                "segment_stats": r["segment_stats"],
                "plot": str(out),
            }
        )

    out_json = plot_dir / ("results_w%d.json" % int(args.wind_deg))
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("wrote", out_json)
    print("plots ->", plot_dir)


if __name__ == "__main__":
    main()
