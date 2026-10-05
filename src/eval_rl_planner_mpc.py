#!/usr/bin/env python3
"""Paper-style eval for RL path planner → MPC tracker (+ zero-plan MPC baseline)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from path_guidance import infer_polyline_closed, prepare_polyline_geometry
from run_py_physics import DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_rl_planner_mpc_env import SailboatRLPlannerMPCEnv
from simulation import POS_X, POS_Y

PAPER_WINDS = (
    (-45.0, 720.0),
    (-135.0, 1400.0),
)
MPC_CTE_RMS = {-45.0: 11.13, -135.0: 6.28}


def _make_env(wind_deg: float, episode_seconds: float) -> SailboatRLPlannerMPCEnv:
    return SailboatRLPlannerMPCEnv(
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
        waypoint_spacing_m=20.0,
        max_lat_offset_m=40.0,
        run_py_fidelity=True,
        use_predefined_sail=True,
        sail_mode="schedule",
    )


def _rollout(
    *,
    mode: str,
    wind_deg: float,
    episode_seconds: float,
    model: PPO | None,
    vecnorm: VecNormalize | None,
) -> dict:
    env = _make_env(wind_deg, episode_seconds)
    obs, _ = env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    geom = prepare_polyline_geometry(traj, infer_polyline_closed(traj))
    perim = max(geom.perim, 1e-6)

    if mode == "policy":
        assert model is not None and vecnorm is not None
        obs_rms = vecnorm.obs_rms

        def _norm(o):
            return np.clip(
                (o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10.0, 10.0
            ).astype(np.float32)

        obs_n = _norm(obs)
    else:
        obs_n = None
        _norm = None

    xs, ys, cts = [], [], []
    max_s = 0.0
    done = False
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    while not done:
        if mode == "zero_plan":
            action = zero
        else:
            action, _ = model.predict(obs_n, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, _, term, trunc, info = env.step(action)
        st = env._integrator.y
        xs.append(float(st[POS_X]))
        ys.append(float(st[POS_Y]))
        cts.append(float(info.get("cross_track", np.nan)))
        max_s = max(max_s, float(info.get("s_progress", 0.0)))
        done = bool(term or trunc)
        if mode == "policy":
            obs_n = _norm(obs)

    ct = np.asarray(cts, dtype=float)
    ct = ct[np.isfinite(ct)]
    return dict(
        label=mode,
        wind_deg=float(wind_deg),
        lap_progress=float(max_s / perim),
        mean_ct=float(np.mean(ct)) if ct.size else float("nan"),
        cte_rms=float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
        mpc_cte_rms=float(MPC_CTE_RMS.get(wind_deg, float("nan"))),
        steps=len(xs),
        xs=xs,
        ys=ys,
        traj=traj,
    )


def _plot(r: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.5, lw=1, label="reference")
    ax.plot(r["xs"], r["ys"], "b-", lw=1.2, label=r["label"])
    if r["xs"]:
        ax.scatter(r["xs"][0], r["ys"][0], c="g", s=30)
        ax.scatter(r["xs"][-1], r["ys"][-1], c="r", s=30)
    ax.set_aspect("equal")
    ax.set_title(
        "%s  wind %.0f°\nprogress %.0f%%  CTE RMS %.1f m (MPC %.1f m)"
        % (
            r["label"],
            r["wind_deg"],
            100.0 * r["lap_progress"],
            r["cte_rms"],
            r["mpc_cte_rms"],
        )
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_planner_mpc_w45")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--vecnorm-path", type=str, default=None)
    p.add_argument("--wind-deg", type=float, default=None)
    p.add_argument("--skip-zero-plan", action="store_true")
    p.add_argument("--skip-policy", action="store_true")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "paper_eval"
    plot_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model_path) if args.model_path else save_dir / "best" / "best_model.zip"
    vecnorm_path = (
        Path(args.vecnorm_path) if args.vecnorm_path else save_dir / "vecnormalize.pkl"
    )

    model = None
    vecnorm = None
    if not args.skip_policy:
        # Dummy env for VecNormalize load / policy space.
        probe = DummyVecEnv([lambda: _make_env(-45.0, 10.0)])
        vecnorm = VecNormalize.load(str(vecnorm_path), probe)
        vecnorm.training = False
        vecnorm.norm_reward = False
        mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
        model = PPO.load(str(mp), device="cpu")
        print("model:", model_path)
        print("vecnorm:", vecnorm_path)

    winds = PAPER_WINDS
    if args.wind_deg is not None:
        winds = [(w, s) for w, s in PAPER_WINDS if abs(w - args.wind_deg) < 1e-6]

    results = []
    modes = []
    if not args.skip_zero_plan:
        modes.append("zero_plan")
    if not args.skip_policy:
        modes.append("policy")

    for mode in modes:
        print("\n=== %s ===" % mode)
        for wind_deg, ep_s in winds:
            print("  wind=%.0f° T=%.0fs ..." % (wind_deg, ep_s), flush=True)
            r = _rollout(
                mode=mode,
                wind_deg=wind_deg,
                episode_seconds=ep_s,
                model=model,
                vecnorm=vecnorm,
            )
            print(
                "  wind=%5.0f°  lap=%5.1f%%  cte_rms=%6.2fm  (MPC %.2fm)"
                % (r["wind_deg"], 100.0 * r["lap_progress"], r["cte_rms"], r["mpc_cte_rms"]),
                flush=True,
            )
            out = plot_dir / ("%s_wind_%d.png" % (mode, int(wind_deg)))
            _plot(r, out)
            results.append(
                {
                    "label": mode,
                    "wind_deg": r["wind_deg"],
                    "lap_progress": r["lap_progress"],
                    "mean_ct": r["mean_ct"],
                    "cte_rms": r["cte_rms"],
                    "mpc_cte_rms": r["mpc_cte_rms"],
                    "plot": str(out),
                }
            )

    out_json = plot_dir / "results.json"
    out_json.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print("\n--- summary ---")
    for row in results:
        print(
            "  %-10s wind %5.0f°  lap %5.1f%%  CTE %6.2f m"
            % (row["label"], row["wind_deg"], 100.0 * row["lap_progress"], row["cte_rms"])
        )
    print("wrote", out_json)
    print("plots ->", plot_dir)


if __name__ == "__main__":
    main()
