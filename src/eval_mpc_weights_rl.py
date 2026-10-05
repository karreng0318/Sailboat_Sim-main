#!/usr/bin/env python3
"""Eval RL-tuned MPC weights vs fixed run.py defaults on paper winds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sailboat_mpc_weights_env import RUNPY_DEFAULT_WEIGHTS, WEIGHT_KEYS, SailboatMPCWeightsEnv

PAPER_WINDS = (
    (-45.0, 720.0),
    (-135.0, 1400.0),
)
# run.py linear MPC baseline on path 1 (from routing table, nonlinear plant)
MPC_CTE_RMS = {-45.0: 11.13, -135.0: 6.28}


def _make_env(
    *,
    path_id: int,
    episode_seconds: float,
    wind_deg: float,
    weight_period: float,
    mpc_interval: int,
    reference_mode: str,
    run_py_fidelity: bool,
    use_predefined_sail: bool,
    sail_mode: str = "apparent_wind",
) -> Monitor:
    tacking = abs(float(wind_deg) + 135.0) < 1e-6
    return Monitor(
        SailboatMPCWeightsEnv(
            path_id=path_id,
            episode_seconds=episode_seconds,
            randomize_wind=False,
            wind_directions_deg=(wind_deg,),
            terminate_on_off_track=False,
            terminate_on_stall=False,
            match_run_py=True,
            fast_integrator=False,
            tacking_guidance=tacking,
            weight_period=weight_period,
            mpc_interval=mpc_interval,
            reference_mode=reference_mode,
            run_py_fidelity=run_py_fidelity,
            use_predefined_sail=use_predefined_sail,
            sail_mode=sail_mode,
        )
    )


def _rollout(
    env: VecNormalize,
    *,
    wind_deg: float,
    policy_fn,
    label: str,
) -> dict:
    obs = env.reset()
    cts, weights_log = [], []
    max_lap = 0.0
    done = False
    while not done:
        action = policy_fn(obs, env)
        obs, _, dones, infos = env.step(action)
        if infos:
            cts.append(float(infos[0].get("cross_track", np.nan)))
            max_lap = max(max_lap, float(infos[0].get("lap_progress", 0.0)))
            w = infos[0].get("mpc_weights", {})
            if w:
                weights_log.append({k: float(w[k]) for k in WEIGHT_KEYS if k in w})
        done = bool(dones[0])

    ct = np.asarray(cts, dtype=float)
    ct = ct[np.isfinite(ct)]
    lap = float(max_lap)
    if weights_log:
        mean_w = {k: float(np.mean([d[k] for d in weights_log if k in d])) for k in WEIGHT_KEYS}
    else:
        mean_w = dict(RUNPY_DEFAULT_WEIGHTS)
    return dict(
        label=label,
        wind_deg=wind_deg,
        lap_progress=lap,
        mean_ct=float(np.mean(ct)) if ct.size else float("nan"),
        cte_rms=float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
        mean_weights=mean_w,
    )


def _default_action(_obs, _env) -> np.ndarray:
    """Action that reproduces ``RUNPY_DEFAULT_WEIGHTS`` under env log-map."""
    from sailboat_mpc_weights_env import WEIGHT_BOUNDS

    out = []
    for key in WEIGHT_KEYS:
        val = float(RUNPY_DEFAULT_WEIGHTS[key])
        lo, hi = WEIGHT_BOUNDS[key]
        out.append(SailboatMPCWeightsEnv._norm_weight(val, lo, hi))
    return np.asarray(out, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="research/path1_mpc_weights_rl")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--weight-period", type=float, default=5.0)
    p.add_argument("--mpc-interval", type=int, default=1)
    p.add_argument("--reference-mode", type=str, default="waypoint")
    p.add_argument("--run-py-fidelity", action="store_true", default=True)
    p.add_argument("--no-run-py-fidelity", dest="run_py_fidelity", action="store_false")
    p.add_argument("--use-predefined-sail", action="store_true", default=False)
    p.add_argument("--no-predefined-sail", dest="use_predefined_sail", action="store_false")
    p.add_argument(
        "--sail-mode",
        type=str,
        default="apparent_wind",
        choices=("apparent_wind", "schedule", "free"),
    )
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--wind-deg", type=float, default=None)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vecnorm_path = save_dir / "vecnormalize.pkl"
    model_path = save_dir / "best" / "best_model.zip"
    if not model_path.exists():
        model_path = save_dir / "ppo_mpc_weights_final.zip"

    winds = PAPER_WINDS
    if args.wind_deg is not None:
        winds = [(w, s) for w, s in PAPER_WINDS if abs(w - args.wind_deg) < 1e-6]

    results = []
    for wind_deg, ep_sec in winds:
        env = DummyVecEnv(
            [
                lambda w=wind_deg, e=ep_sec: _make_env(
                    path_id=args.path_id,
                    episode_seconds=e,
                    wind_deg=w,
                    weight_period=args.weight_period,
                    mpc_interval=args.mpc_interval,
                    reference_mode=args.reference_mode,
                    run_py_fidelity=bool(args.run_py_fidelity),
                    use_predefined_sail=bool(args.use_predefined_sail),
                    sail_mode=str(args.sail_mode),
                )
            ]
        )
        env = VecNormalize.load(str(vecnorm_path), env) if vecnorm_path.exists() else VecNormalize(
            env, norm_obs=True, norm_reward=False, clip_obs=10.0
        )
        env.training = False
        env.norm_reward = False

        print("\n=== wind %.0f°  default MPC weights ===" % wind_deg)
        r0 = _rollout(
            env,
            wind_deg=wind_deg,
            policy_fn=lambda obs, e: _default_action(obs, e).reshape(1, -1),
            label="default_weights",
        )
        print(
            "  lap=%.0f%%  mean_ct=%.2fm  cte_rms=%.2fm  (MPC ref %.2fm)"
            % (100 * r0["lap_progress"], r0["mean_ct"], r0["cte_rms"], MPC_CTE_RMS[wind_deg])
        )
        results.append(r0)

        if model_path.exists():
            mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
            model = PPO.load(str(mp), env=env, device="cpu")
            print("=== wind %.0f°  RL-tuned weights (%s) ===" % (wind_deg, model_path.name))

            def _rl_policy(obs, _e, m=model):
                a, _ = m.predict(obs, deterministic=True)
                return a

            r1 = _rollout(env, wind_deg=wind_deg, policy_fn=_rl_policy, label="rl_weights")
            print(
                "  lap=%.0f%%  mean_ct=%.2fm  cte_rms=%.2fm  (MPC ref %.2fm)"
                % (100 * r1["lap_progress"], r1["mean_ct"], r1["cte_rms"], MPC_CTE_RMS[wind_deg])
            )
            print("  mean weights:", {k: round(r1["mean_weights"][k], 2) for k in WEIGHT_KEYS})
            results.append(r1)
        env.close()

    passed = any(
        r["label"] == "rl_weights"
        and r["cte_rms"] <= MPC_CTE_RMS[r["wind_deg"]]
        and r["lap_progress"] > 0.25
        for r in results
    )
    out_path = Path(args.out_json) if args.out_json else save_dir / "eval_results.json"
    out_path.write_text(json.dumps(dict(passed=passed, results=results), indent=2, default=float) + "\n")
    print("\nWrote", out_path)
    if args.out_json and not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
