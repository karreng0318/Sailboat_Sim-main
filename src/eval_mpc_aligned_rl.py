#!/usr/bin/env python3
"""Closed-loop eval for MPC-aligned RL on paper winds (-45° / -135°)."""

from __future__ import annotations

import argparse
import json
import math
import sys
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
from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv

PAPER_WINDS = (
    (-45.0, 720.0),
    (-135.0, 1400.0),
)
MPC_CTE_RMS = {-45.0: 11.13, -135.0: 6.28}


def _make_env(
    *,
    path_id: int,
    episode_seconds: float,
    wind_deg: float,
    sail_mode: str = "apparent_wind",
) -> Monitor:
    return Monitor(
        SailboatMPCAlignedEnv(
            path_id=path_id,
            episode_seconds=episode_seconds,
            randomize_wind=False,
            wind_directions_deg=(wind_deg,),
            tacking_guidance=False,
            tiered_reward=False,
            reward_mode="track",
            reference_progress_mode="instant",
            terminate_on_off_track=False,
            terminate_on_stall=False,
            match_run_py=True,
            traj_points=DEFAULT_TRAJ_POINTS,
            max_traj_points=MAX_CONTROL_TRAJ_POINTS,
            curriculum_segment_m=None,
            sail_mode=sail_mode,
        )
    )


def _lap_progress_from_s(max_s_progress: float, perim: float) -> float:
    """Monotonic along-path progress (not endpoint projection on closed loops)."""
    return float(max(0.0, max_s_progress) / max(perim, 1e-6))


def _rollout(model: PPO, env: VecNormalize, wind_deg: float) -> dict:
    base = env.venv.envs[0].unwrapped
    traj = np.asarray(base._traj_xy, dtype=float)
    geom = prepare_polyline_geometry(traj, infer_polyline_closed(traj))
    perim = max(geom.perim, 1e-6)

    obs = env.reset()
    xs, ys, cts = [], [], []
    max_s_progress = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        st = base._integrator.y
        xs.append(float(st[0]))
        ys.append(float(st[1]))
        if infos:
            cts.append(float(infos[0].get("cross_track", np.nan)))
            max_s_progress = max(
                max_s_progress, float(infos[0].get("s_progress", 0.0))
            )
        done = bool(dones[0])

    ct = np.asarray(cts, dtype=float)
    ct = ct[np.isfinite(ct)]
    return dict(
        wind_deg=wind_deg,
        lap_progress=_lap_progress_from_s(max_s_progress, perim),
        mean_ct=float(np.mean(ct)) if ct.size else float("nan"),
        cte_rms=float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
        steps=len(xs),
        xs=xs,
        ys=ys,
        traj=traj,
    )


def _plot(rollout: dict, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    traj = rollout["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.5, lw=1, label="reference")
    ax.plot(rollout["xs"], rollout["ys"], "b-", lw=1.2, label="RL")
    ax.scatter(rollout["xs"][0], rollout["ys"][0], c="g", s=30)
    ax.scatter(rollout["xs"][-1], rollout["ys"][-1], c="r", s=30)
    ax.set_aspect("equal")
    ax.set_title(
        "%s\nwind %.0f°  progress %.0f%%  CTE RMS %.1f m (MPC %.1f m)"
        % (
            title,
            rollout["wind_deg"],
            100.0 * rollout["lap_progress"],
            rollout["cte_rms"],
            MPC_CTE_RMS.get(rollout["wind_deg"], float("nan")),
        )
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def eval_model(
    *,
    label: str,
    model_path: Path,
    vecnorm_path: Path,
    path_id: int,
    plot_dir: Path | None,
    wind_deg: float | None = None,
    sail_mode: str = "apparent_wind",
) -> list[dict]:
    results = []
    print("\n=== %s ===" % label)
    print("model:", model_path)
    print("vecnorm:", vecnorm_path)
    print("sail_mode:", sail_mode)

    winds = PAPER_WINDS
    if wind_deg is not None:
        winds = [(w, s) for w, s in PAPER_WINDS if abs(w - wind_deg) < 1e-6]

    for wind_deg, ep_sec in winds:
        env = DummyVecEnv(
            [
                lambda w=wind_deg, e=ep_sec, sm=sail_mode: _make_env(
                    path_id=path_id, episode_seconds=e, wind_deg=w, sail_mode=sm
                )
            ]
        )
        env = VecNormalize.load(str(vecnorm_path), env)
        env.training = False
        env.norm_reward = False

        mp = model_path.with_suffix("") if model_path.suffix == ".zip" else model_path
        model = PPO.load(str(mp), env=env, device="cpu")
        r = _rollout(model, env, wind_deg)
        mpc = MPC_CTE_RMS[wind_deg]
        delta = r["cte_rms"] - mpc
        print(
            "  wind=%4.0f°  t=%.0fs  lap=%3.0f%%  mean_ct=%.2fm  cte_rms=%.2fm  (MPC %.2fm, Δ%+.2fm)"
            % (
                wind_deg,
                r["steps"] * 0.1,
                100.0 * r["lap_progress"],
                r["mean_ct"],
                r["cte_rms"],
                mpc,
                delta,
            )
        )
        if plot_dir is not None:
            out = plot_dir / ("%s_wind_%d.png" % (label.replace(" ", "_"), int(wind_deg)))
            _plot(r, out, label)
        results.append(dict(label=label, **{k: v for k, v in r.items() if k not in ("xs", "ys", "traj")}))
        env.close()
    return results


def _passes_paper_eval(result: dict) -> bool:
    mpc = MPC_CTE_RMS[result["wind_deg"]]
    return result["cte_rms"] <= mpc and result["lap_progress"] > 0.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_dagger_long_ft")
    p.add_argument("--plot-dir", type=str, default=None)
    p.add_argument("--model-path", type=str, default=None, help="Override policy .zip")
    p.add_argument("--vecnorm-path", type=str, default=None, help="Override vecnormalize.pkl")
    p.add_argument("--label", type=str, default=None, help="Label for --model-path eval")
    p.add_argument("--out-json", type=str, default=None, help="Write results JSON (exit 0 if all pass)")
    p.add_argument(
        "--all-checkpoints",
        action="store_true",
        help="Also eval checkpoints/iter_* (default: best only).",
    )
    p.add_argument(
        "--wind-deg",
        type=float,
        default=None,
        help="Eval a single wind only (e.g. -45). Default: both paper winds.",
    )
    p.add_argument(
        "--sail-mode",
        type=str,
        default="apparent_wind",
        choices=("apparent_wind", "schedule", "free"),
    )
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vecnorm = Path(args.vecnorm_path) if args.vecnorm_path else save_dir / "vecnormalize.pkl"
    plot_dir = Path(args.plot_dir) if args.plot_dir else save_dir / "paper_eval"
    plot_dir.mkdir(parents=True, exist_ok=True)

    if args.model_path:
        models = [(args.label or "custom", Path(args.model_path))]
    else:
        models = [("best", save_dir / "best" / "best_model.zip")]
        final = save_dir / "ppo_mpc_aligned_final.zip"
        if final.exists():
            models.append(("final", final))
        if args.all_checkpoints:
            ckpt_root = save_dir / "checkpoints"
            if ckpt_root.is_dir():
                for ckpt in sorted(ckpt_root.glob("iter_*/policy.zip")):
                    models.append((ckpt.parent.name, ckpt))

    all_results = []
    for label, mp in models:
        if not mp.exists():
            print("SKIP (missing):", mp)
            continue
        vn = vecnorm
        if ckpt_vn := mp.parent / "vecnormalize.pkl":
            if ckpt_vn.exists() and args.model_path is None and "iter_" in label:
                vn = ckpt_vn
        all_results.extend(
            eval_model(
                label=label,
                model_path=mp,
                vecnorm_path=vn,
                path_id=args.path_id,
                plot_dir=plot_dir,
                wind_deg=args.wind_deg,
                sail_mode=args.sail_mode,
            )
        )

    print("\n--- summary vs MPC (CTE RMS, lower is better) ---")
    summary = []
    by_label: dict[str, dict[float, dict]] = {}
    for r in all_results:
        mpc = MPC_CTE_RMS[r["wind_deg"]]
        ok = _passes_paper_eval(r)
        mark = "✓" if ok else " "
        print(
            "  [%s] %-12s wind %4.0f°  lap %3.0f%%  CTE RMS %6.2f m  (MPC %5.2f m)"
            % (mark, r["label"], r["wind_deg"], 100.0 * r["lap_progress"], r["cte_rms"], mpc)
        )
        row = {
            "label": r["label"],
            "wind_deg": r["wind_deg"],
            "lap_progress": r["lap_progress"],
            "mean_ct": r["mean_ct"],
            "cte_rms": r["cte_rms"],
            "mpc_cte_rms": mpc,
            "pass": ok,
        }
        summary.append(row)
        by_label.setdefault(r["label"], {})[r["wind_deg"]] = row

    if args.wind_deg is not None:
        passed = bool(all_results) and all(r["pass"] for r in all_results)
    else:
        paper_winds = [w for w, _ in PAPER_WINDS]
        passed = any(
            all(by_label[label].get(w, {}).get("pass") for w in paper_winds)
            for label in by_label
            if len(by_label[label]) >= len(paper_winds)
        )
    print("plots ->", plot_dir)

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(passed=passed, results=summary)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print("Wrote", out)

    if args.out_json and not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
