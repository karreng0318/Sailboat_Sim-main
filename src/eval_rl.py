#!/usr/bin/env python3
"""
Evaluate RL policy on the **full** reference trajectory.

Default: one episode per wind direction (12 headings), long enough to attempt
a full lap; only time limit ends the episode (no early off-track abort).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from generate_global_traj import generate_global_trajectory
from path_guidance import (
    downsample_trajectory,
    estimate_loop_duration_seconds,
    infer_polyline_closed,
    prepare_polyline_geometry,
)
from sailboat_gym_env import SailboatGymEnv

ALGORITHMS = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}
WIND_DIRECTIONS_12_DEG = [float(30 * i) for i in range(12)]


def _rollout_episode(model, env, sample_time: float = 0.1, deterministic: bool = True):
    base = env.venv.envs[0].unwrapped
    obs = env.reset()
    xs, ys, cts, hes, rs, wind_dirs, lap_prog = [], [], [], [], [], [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, dones, infos = env.step(action)
        st = base._integrator.y
        xs.append(float(st[0]))
        ys.append(float(st[1]))
        if infos:
            inf = infos[0]
            cts.append(inf.get("cross_track", np.nan))
            hes.append(inf.get("heading_err", np.nan))
            wind_dirs.append(inf.get("wind_direction_deg", np.nan))
            lap_prog.append(inf.get("lap_progress", np.nan))
        rs.append(float(reward[0]))
        done = bool(dones[0])
    path_len = (
        sum(
            math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            for i in range(len(xs) - 1)
        )
        if len(xs) > 1
        else 0.0
    )
    perim = float(getattr(base._path_geom, "perim", path_len))
    return dict(
        xs=xs,
        ys=ys,
        cts=cts,
        hes=hes,
        rs=rs,
        wind_dirs=wind_dirs,
        lap_progress=float(lap_prog[-1]) if lap_prog else 0.0,
        path_perimeter_m=perim,
        return_sum=sum(rs),
        steps=len(xs),
        episode_seconds=len(xs) * sample_time,
        path_len=path_len,
        mean_ct=float(np.nanmean(cts)) if cts else float("nan"),
        final_ct=float(cts[-1]) if cts else float("nan"),
    )


def _save_plot(traj_xy, rollout, out_path: Path, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ax = axes[0, 0]
    ax.plot(traj_xy[:, 0], traj_xy[:, 1], "k--", lw=1, alpha=0.5, label="reference")
    ax.plot(rollout["xs"], rollout["ys"], "b-", lw=1.2, label="RL boat")
    ax.scatter(rollout["xs"][0], rollout["ys"][0], c="g", s=40, label="start")
    ax.scatter(rollout["xs"][-1], rollout["ys"][-1], c="r", s=40, label="end")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8)
    lap_pct = 100.0 * rollout.get("lap_progress", 0.0)
    ax.set_title(f"{title}\nlap {lap_pct:.0f}%  path {rollout['path_len']:.0f}m")
    ax.grid(True, alpha=0.3)

    t = np.arange(len(rollout["cts"])) * 0.1
    axes[0, 1].plot(t, rollout["cts"], "r-")
    axes[0, 1].set_ylabel("cross-track [m]")
    axes[1, 0].plot(t, np.array(rollout["hes"]) * 180 / np.pi, "g-")
    axes[1, 0].set_ylabel("heading err [deg]")
    axes[1, 1].plot(t, np.cumsum(rollout["rs"]), "b-")
    axes[1, 1].set_ylabel("cum. reward")
    for a in axes.flat:
        a.set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Full-course RL evaluation.")
    parser.add_argument("--algo", default="ppo", choices=list(ALGORITHMS.keys()))
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--vecnorm", type=str, default=None)
    parser.add_argument(
        "--path-id",
        type=int,
        default=1,
        help="generate_global_traj preset (1–4 B-splines, 7–12 open probes)",
    )
    parser.add_argument("--waves", action="store_true")
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=0.0,
        help="Max sim time per wind [s]; 0 = auto from loop perimeter",
    )
    parser.add_argument("--plot-dir", type=str, default=None, help="Directory for PNGs")
    parser.add_argument(
        "--objective",
        choices=["path", "marks"],
        default="path",
        help="Must match how the model was trained ('marks' = waypoint rounding).",
    )
    parser.add_argument("--mark-radius", type=float, default=25.0)
    parser.add_argument(
        "--reward-mode",
        choices=["track", "vmg"],
        default="track",
        help="Must match how the model was trained (changes observation dimension).",
    )
    parser.add_argument(
        "--tiered-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Must match training (--no-tiered-reward for baseline ablation).",
    )
    parser.add_argument(
        "--wind-sweep",
        type=str,
        default=",".join(str(int(d)) for d in WIND_DIRECTIONS_12_DEG),
        help="One full-course episode per wind direction [deg]",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if model_path.suffix == ".zip":
        model_path = model_path.with_suffix("")

    traj, _, _ = generate_global_trajectory(path_selected=args.path_id, N=2000)
    traj_xy = downsample_trajectory(np.asarray(traj)[:, :2], 800)
    ep_seconds = float(args.episode_seconds)
    if ep_seconds <= 0:
        ep_seconds = estimate_loop_duration_seconds(traj_xy, speed_mps=1.2, margin=1.3)
    perim = float(
        prepare_polyline_geometry(traj_xy, infer_polyline_closed(traj_xy)).perim
    )

    wind_sweep = [float(x.strip()) for x in args.wind_sweep.split(",") if x.strip()]
    plot_dir = Path(args.plot_dir) if args.plot_dir else None
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)

    vecnorm_path = args.vecnorm or model_path.parent / "vecnormalize.pkl"

    print(
        "Full-course eval: %.0f s max per wind, perimeter %.0f m, %d wind directions"
        % (ep_seconds, perim, len(wind_sweep))
    )

    def make_env(wind_deg: float):
        return SailboatGymEnv(
            path_id=args.path_id,
            sim_waves=args.waves,
            episode_seconds=ep_seconds,
            curriculum_segment_m=None,
            randomize_wind=False,
            wind_directions_deg=(wind_deg,),
            objective=args.objective,
            reward_mode=args.reward_mode,
            tiered_reward=args.tiered_reward,
            mark_radius=args.mark_radius,
            terminate_on_off_track=False,
            terminate_on_stall=False,
        )

    for wd in wind_sweep:
        env = DummyVecEnv([lambda w=wd: make_env(w)])
        if Path(vecnorm_path).exists():
            env = VecNormalize.load(str(vecnorm_path), env)
            env.training = False
            env.norm_reward = False
        model = ALGORITHMS[args.algo].load(str(model_path), env=env)
        r = _rollout_episode(model, env)
        print(
            "  wind=%3.0f°  t=%.0fs  lap=%3.0f%%  boat_path=%.0fm  mean_ct=%.1fm  return=%.0f"
            % (
                wd,
                r["episode_seconds"],
                100.0 * r["lap_progress"],
                r["path_len"],
                r["mean_ct"],
                r["return_sum"],
            )
        )
        if plot_dir:
            out = plot_dir / ("eval_wind_%03d.png" % int(wd))
            _save_plot(traj_xy, r, out, "wind %.0f° full course" % wd)
        env.close()

    if plot_dir:
        print("Plots saved under", plot_dir)


if __name__ == "__main__":
    main()
