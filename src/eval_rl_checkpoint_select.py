#!/usr/bin/env python3
"""Eval RL checkpoint selector vs sequential next-3 baseline."""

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
from sailboat_rl_checkpoint_select_env import SailboatRLCheckpointSelectEnv


def _action_for_indices(indices, window: int) -> np.ndarray:
    """Inverse map of env rank→index for a known window size."""
    w = max(int(window), 2)
    out = []
    for k in indices:
        a = 2.0 * float(k) / float(w - 1) - 1.0
        out.append(a)
    return np.asarray(out, dtype=np.float32)


def _make_env(wind_deg: float, ep_s: float, spacing: float, window: int, n_select: int):
    return SailboatRLCheckpointSelectEnv(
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
        spacing_m=spacing,
        candidate_window=window,
        n_select=n_select,
        n_local_points=10,
        plan_period=5.0,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _rollout(mode: str, wind: float, ep_s: float, spacing: float, window: int, n_select: int, model, obs_rms):
    env = _make_env(wind, ep_s, spacing, window, n_select)
    obs, info = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    seq = _action_for_indices(list(range(n_select)), window)
    xs, ys, cts, sels = [], [], [], []

    def _norm(o):
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10).astype(np.float32)

    obs_n = _norm(obs) if mode == "policy" else None
    done = False
    while not done:
        if mode == "sequential":
            a = seq
        else:
            a, _ = model.predict(obs_n, deterministic=True)
            a = np.asarray(a, dtype=np.float32).reshape(-1)
        obs, _, term, trunc, info = env.step(a)
        xs.extend(info.get("xs", []))
        ys.extend(info.get("ys", []))
        cts.append(float(info["cross_track"]))
        sels.append(list(info["selected_global"]))
        done = bool(term or trunc)
        if mode == "policy":
            obs_n = _norm(obs)

    return dict(
        label=mode,
        wind_deg=wind,
        lap_progress=float(info["lap_progress"]),
        cte_rms=float(np.sqrt(np.mean(np.square(cts)))) if cts else float("nan"),
        mean_ct=float(np.mean(cts)) if cts else float("nan"),
        selected_hist=sels,
        xs=xs,
        ys=ys,
        traj=traj,
        checkpoints=env._checkpoints.copy() if env._checkpoints is not None else None,
        n_checkpoints=int(info["n_checkpoints"]),
    )


def _plot(r: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="reference")
    ax.plot(r["xs"], r["ys"], "-", color="#d95f02", lw=1.6, alpha=0.9, label="boat")
    cps = r.get("checkpoints")
    if cps is not None:
        ax.scatter(cps[:, 0], cps[:, 1], s=10, c="#777", alpha=0.35, label="global CPs")
        # highlight last selected set
        if r["selected_hist"]:
            last = r["selected_hist"][-1]
            for i in last:
                if 0 <= i < len(cps):
                    ax.scatter(cps[i, 0], cps[i, 1], s=40, c="#e7298a", zorder=5)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "%s  wind %.0f°\nprogress %.0f%%  CTE_rms %.1fm"
        % (r["label"], r["wind_deg"], 100 * r["lap_progress"], r["cte_rms"])
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_cp_select_w135")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vecnorm-path", type=str, default=None)
    p.add_argument("--winds", type=str, default="-135,-45")
    p.add_argument("--episode-seconds", type=float, default=1400.0)
    p.add_argument("--spacing-m", type=float, default=25.0)
    p.add_argument("--candidate-window", type=int, default=8)
    p.add_argument("--n-select", type=int, default=3)
    p.add_argument("--skip-policy", action="store_true")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "cp_select_eval"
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
            probe = DummyVecEnv(
                [
                    lambda: _make_env(
                        winds[0], 10.0, args.spacing_m, args.candidate_window, args.n_select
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
            print("policy missing; sequential only")
            args.skip_policy = True

    results = []
    for wind in winds:
        ep = float(args.episode_seconds)
        if abs(wind + 45.0) < 1e-6:
            ep = min(ep, 720.0)
        modes = ["sequential"]
        if not args.skip_policy:
            modes.append("policy")
        for mode in modes:
            print("=== %s wind=%.0f ===" % (mode, wind), flush=True)
            r = _rollout(
                mode,
                wind,
                ep,
                args.spacing_m,
                args.candidate_window,
                args.n_select,
                model,
                obs_rms,
            )
            print(
                "  progress %.1f%%  cte_rms=%.1fm  last_sel=%s"
                % (
                    100 * r["lap_progress"],
                    r["cte_rms"],
                    r["selected_hist"][-1] if r["selected_hist"] else None,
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
                    "n_checkpoints": r["n_checkpoints"],
                    "plot": str(out),
                }
            )

    out_json = plot_dir / "results.json"
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
