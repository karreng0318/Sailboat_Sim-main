#!/usr/bin/env python3
"""Train PPO residual policy on top of run.py MPC (path 1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sailboat_mpc_residual_env import SailboatMPCResidualEnv
from train_rl import CurriculumCallback, WIND_DIRECTIONS_12_DEG, _full_course_seconds

WIND_12 = list(WIND_DIRECTIONS_12_DEG)


def make_env(args, *, eval_mode: bool):
    def _f():
        ep = float(args.episode_seconds)
        if eval_mode:
            ep = float(args.eval_episode_seconds)
            if ep <= 0:
                ep = _full_course_seconds(args.path_id)
        seg = None
        if not eval_mode and args.curriculum:
            seg = float(args.curriculum_start_m)
        winds = getattr(args, "train_winds", WIND_12) if not eval_mode else None
        return Monitor(
            SailboatMPCResidualEnv(
                path_id=args.path_id,
                episode_seconds=ep,
                curriculum_segment_m=seg,
                randomize_wind=not eval_mode,
                wind_directions_deg=winds,
                terminate_on_off_track=not eval_mode,
                terminate_on_stall=not eval_mode,
                tiered_reward=False,
                match_run_py=bool(getattr(args, "match_run_py", True)),
                sail_mode=str(getattr(args, "sail_mode", "apparent_wind")),
                residual_rudder_rad=float(args.residual_rudder_rad),
                residual_sail_rad=float(args.residual_sail_rad),
            )
        )

    return _f


def build_env(args, *, eval_mode: bool):
    venv = DummyVecEnv([make_env(args, eval_mode=eval_mode)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=not eval_mode, clip_obs=10.0)
    if eval_mode:
        venv.training = False
        venv.norm_reward = False
    return venv


def main():
    p = argparse.ArgumentParser(description="MPC + residual NN (PPO) on path 1")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--episode-seconds", type=float, default=720.0)
    p.add_argument("--eval-episode-seconds", type=float, default=0.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_mpc_residual")
    p.add_argument("--net-arch", type=str, default="256,256,256,256")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--residual-rudder-rad", type=float, default=0.35)
    p.add_argument("--residual-sail-rad", type=float, default=0.25)
    p.add_argument(
        "--sail-mode",
        type=str,
        default="apparent_wind",
        choices=("apparent_wind", "schedule", "free"),
        help="Fixed sail mapping; residual acts on rudder only unless free.",
    )
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--curriculum-start-m", type=float, default=400.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--match-run-py", action="store_true", default=True)
    p.add_argument("--no-match-run-py", dest="match_run_py", action="store_false")
    p.add_argument(
        "--wind-directions",
        type=str,
        default="-45,-135",
        help="Comma-separated training winds (default: paper winds).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PPO device: auto, cuda, or cpu.",
    )
    args = p.parse_args()
    args.train_winds = [
        float(x.strip()) for x in args.wind_directions.split(",") if x.strip()
    ]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]

    train_env = DummyVecEnv([make_env(args, eval_mode=False) for _ in range(args.n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = build_env(args, eval_mode=True)
    eval_env.obs_rms = train_env.obs_rms

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(save_dir / "best"),
            log_path=str(save_dir / "eval"),
            eval_freq=25_000,
            n_eval_episodes=4,
            deterministic=True,
        )
    ]
    if args.curriculum:
        train_env.env_method("set_curriculum_segment_m", args.curriculum_start_m)
        callbacks.append(
            CurriculumCallback(
                train_env,
                total_timesteps=args.timesteps,
                start_m=args.curriculum_start_m,
            )
        )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        ent_coef=args.ent_coef,
        policy_kwargs=dict(net_arch=dict(pi=hidden, vf=hidden)),
        verbose=1,
        seed=args.seed,
        device=args.device,
        tensorboard_log=str(save_dir / "tb"),
    )
    print(
        "MPC+residual PPO path %d: %d steps, winds=%s, sail=%s, res_rud=%.2f rad -> %s"
        % (
            args.path_id,
            args.timesteps,
            args.train_winds,
            args.sail_mode,
            args.residual_rudder_rad,
            save_dir,
        )
    )
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(str(save_dir / "ppo_mpc_residual_final"))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
