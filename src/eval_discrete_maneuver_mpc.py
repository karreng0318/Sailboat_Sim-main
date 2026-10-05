#!/usr/bin/env python3
"""Eval discrete tack/jibe policy vs FOLLOW-only MPC baseline."""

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
from sailboat_discrete_maneuver_mpc_env import (
    MODE_FOLLOW,
    MODE_NAMES,
    SailboatDiscreteManeuverMPCEnv,
)

COLORS = {
    "FOLLOW": "#1b9e77",
    "TACK_PORT": "#d95f02",
    "TACK_STBD": "#7570b3",
    "JIBE_PORT": "#e7298a",
    "JIBE_STBD": "#66a61e",
}


def _make_env(wind_deg: float, episode_seconds: float) -> SailboatDiscreteManeuverMPCEnv:
    return SailboatDiscreteManeuverMPCEnv(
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
        plan_period=5.0,
        n_waypoints=4,
        waypoint_spacing_m=25.0,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _rollout(mode_label: str, wind_deg: float, ep_s: float, model, obs_rms) -> dict:
    env = _make_env(wind_deg, ep_s)
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    cts: list[float] = []
    mode_hist: list[int] = []

    def _norm(o):
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(
            np.float32
        )

    obs_n = _norm(obs) if mode_label == "policy" else None
    done = False
    while not done:
        if mode_label == "follow":
            a = MODE_FOLLOW
        else:
            a, _ = model.predict(obs_n, deterministic=True)
            a = int(np.asarray(a).reshape(-1)[0])
        obs, _, term, trunc, info = env.step(a)
        cts.append(float(info["cross_track"]))
        mode_hist.append(int(info["mode"]))
        done = bool(term or trunc)
        if mode_label == "policy":
            obs_n = _norm(obs)

    # Flush any open segment still buffered.
    if getattr(env, "_seg_xs", None):
        env._flush_mode_segment()

    counts = {name: 0 for name in MODE_NAMES}
    for m in mode_hist:
        counts[MODE_NAMES[int(m)]] += 1
    total = max(len(mode_hist), 1)
    mode_frac = {k: v / total for k, v in counts.items()}

    return dict(
        label=mode_label,
        wind_deg=wind_deg,
        lap_progress=float(info["lap_progress"]),
        cte_rms=float(np.sqrt(np.mean(np.square(cts)))) if cts else float("nan"),
        mean_ct=float(np.mean(cts)) if cts else float("nan"),
        n_switches=int(info["n_switches"]),
        mode_frac=mode_frac,
        mode_paths=info.get("mode_paths", []),
        traj=traj,
    )


def _plot(r: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="reference")
    for seg in r["mode_paths"]:
        xs, ys = seg["xs"], seg["ys"]
        if not xs:
            continue
        name = seg["mode_name"]
        ax.plot(xs, ys, "-", color=COLORS.get(name, "#333"), lw=1.7, alpha=0.9)
    for name in MODE_NAMES:
        ax.plot([], [], color=COLORS[name], lw=2, label=name)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "%s  wind %.0f°\nprogress %.0f%%  CTE_rms %.1fm  switches %d"
        % (
            r["label"],
            r["wind_deg"],
            100.0 * r["lap_progress"],
            r["cte_rms"],
            r["n_switches"],
        )
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_discrete_maneuver_w135")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vecnorm-path", type=str, default=None)
    p.add_argument("--winds", type=str, default="-135,-45")
    p.add_argument("--episode-seconds", type=float, default=1400.0)
    p.add_argument("--skip-policy", action="store_true")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "maneuver_eval"
    plot_dir.mkdir(parents=True, exist_ok=True)
    winds = [float(x.strip()) for x in args.winds.split(",") if x.strip()]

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
            probe = DummyVecEnv([lambda: _make_env(winds[0], 10.0)])
            vn = VecNormalize.load(str(vecnorm_path), probe)
            vn.training = False
            obs_rms = vn.obs_rms
            mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
            model = PPO.load(str(mp), device="cpu")
            print("loaded", model_path)
        else:
            print("policy missing; FOLLOW baseline only")
            args.skip_policy = True

    results = []
    for wind in winds:
        ep = float(args.episode_seconds)
        if abs(wind + 45.0) < 1e-6:
            ep = min(ep, 720.0)
        modes = ["follow"]
        if not args.skip_policy:
            modes.append("policy")
        for mode in modes:
            print("=== %s wind=%.0f ===" % (mode, wind), flush=True)
            r = _rollout(mode, wind, ep, model, obs_rms)
            print(
                "  progress %.1f%%  cte_rms=%.1fm  switches=%d  modes=%s"
                % (
                    100 * r["lap_progress"],
                    r["cte_rms"],
                    r["n_switches"],
                    {k: round(v, 2) for k, v in r["mode_frac"].items() if v > 0},
                ),
                flush=True,
            )
            out = plot_dir / ("%s_wind_%d.png" % (mode, int(wind)))
            _plot(r, out)
            results.append(
                {
                    "label": mode,
                    "wind_deg": r["wind_deg"],
                    "lap_progress": r["lap_progress"],
                    "cte_rms": r["cte_rms"],
                    "mean_ct": r["mean_ct"],
                    "n_switches": r["n_switches"],
                    "mode_frac": r["mode_frac"],
                    "plot": str(out),
                }
            )

    out_json = plot_dir / "results.json"
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("wrote", out_json)
    print("plots ->", plot_dir)


if __name__ == "__main__":
    main()
