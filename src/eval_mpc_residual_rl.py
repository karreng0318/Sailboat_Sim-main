#!/usr/bin/env python3
"""Closed-loop eval for MPC+residual RL on paper winds (-45° / -135°)."""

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
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from path_guidance import infer_polyline_closed, prepare_polyline_geometry, project_point_on_polyline_geom
from run_py_physics import DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_mpc_residual_env import SailboatMPCResidualEnv

PAPER_WINDS = (
    (-45.0, 720.0),
    (-135.0, 1400.0),
)
MPC_CTE_RMS = {-45.0: 11.13, -135.0: 6.28}


def _make_env(*, path_id: int, episode_seconds: float, wind_deg: float, seg_m: float | None) -> Monitor:
    return Monitor(
        SailboatMPCResidualEnv(
            path_id=path_id,
            episode_seconds=episode_seconds,
            randomize_wind=False,
            wind_directions_deg=(wind_deg,),
            tiered_reward=False,
            reference_progress_mode="instant",
            terminate_on_off_track=False,
            terminate_on_stall=False,
            match_run_py=True,
            traj_points=DEFAULT_TRAJ_POINTS,
            max_traj_points=MAX_CONTROL_TRAJ_POINTS,
            curriculum_segment_m=seg_m,
        )
    )


def _rollout(model: PPO, env: VecNormalize, wind_deg: float) -> dict:
    base = env.venv.envs[0].unwrapped
    traj = np.asarray(base._traj_xy, dtype=float)
    geom = prepare_polyline_geometry(traj, infer_polyline_closed(traj))

    obs = env.reset()
    xs, ys, cts = [], [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        st = base._integrator.y
        xs.append(float(st[0]))
        ys.append(float(st[1]))
        if infos:
            cts.append(float(infos[0].get("cross_track", np.nan)))
        done = bool(dones[0])

    s_end, _, _ = project_point_on_polyline_geom(geom, xs[-1], ys[-1])
    ct = np.asarray(cts, dtype=float)
    ct = ct[np.isfinite(ct)]
    return dict(
        wind_deg=wind_deg,
        lap_progress=float(s_end / max(geom.perim, 1e-6)),
        mean_ct=float(np.mean(ct)) if ct.size else float("nan"),
        cte_rms=float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
        steps=len(xs),
    )


def eval_model(
    *,
    label: str,
    model_path: Path,
    vecnorm_path: Path,
    path_id: int,
    seg_m: float | None,
) -> list[dict]:
    results = []
    print("\n=== %s ===" % label)
    for wind_deg, ep_sec in PAPER_WINDS:
        env = DummyVecEnv(
            [lambda w=wind_deg, e=ep_sec: _make_env(path_id=path_id, episode_seconds=e, wind_deg=w, seg_m=seg_m)]
        )
        env = VecNormalize.load(str(vecnorm_path), env)
        env.training = False
        env.norm_reward = False
        mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
        model = PPO.load(str(mp), env=env, device="cpu")
        r = _rollout(model, env, wind_deg)
        mpc = MPC_CTE_RMS[wind_deg]
        print(
            "  wind=%4.0f°  lap=%3.0f%%  cte_rms=%.2fm  (MPC %.2fm)"
            % (wind_deg, 100.0 * r["lap_progress"], r["cte_rms"], mpc)
        )
        results.append(dict(label=label, **r))
        env.close()
    return results


def pass_paper_criteria(results: list[dict]) -> bool:
    by_wind = {int(r["wind_deg"]): r for r in results}
    ok45 = (
        by_wind[-45]["cte_rms"] < 15.0
        and by_wind[-45]["lap_progress"] > 0.25
    )
    ok135 = (
        by_wind[-135]["cte_rms"] < 12.0
        and by_wind[-135]["lap_progress"] > 0.05
    )
    print(
        "  pass -45=%s  -135=%s  overall=%s"
        % (ok45, ok135, ok45 and ok135)
    )
    return ok45 and ok135


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, default="rl_models_path1_mpc_residual")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--segment-m", type=float, default=0.0, help="0 = full loop")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vecnorm = save_dir / "vecnormalize.pkl"
    seg_m = None if args.segment_m <= 0 else float(args.segment_m)

    all_results = []
    for label, name in [
        ("best", "best/best_model.zip"),
        ("final", "ppo_mpc_residual_final.zip"),
    ]:
        mp = save_dir / name
        if mp.exists():
            all_results.extend(
                eval_model(
                    label=label,
                    model_path=mp,
                    vecnorm_path=vecnorm,
                    path_id=args.path_id,
                    seg_m=seg_m,
                )
            )

    passed = pass_paper_criteria(all_results[-2:] if len(all_results) >= 2 else all_results)
    out = dict(results=all_results, passed=passed)
    out_path = Path(args.out_json) if args.out_json else save_dir / "paper_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("Wrote", out_path)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
