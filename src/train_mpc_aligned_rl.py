#!/usr/bin/env python3
"""Train PPO with MPC-aligned observations on path 1."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv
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
        return Monitor(
            SailboatMPCAlignedEnv(
                path_id=args.path_id,
                episode_seconds=ep,
                curriculum_segment_m=seg,
                randomize_wind=not eval_mode,
                wind_directions_deg=getattr(args, "train_winds", WIND_12) if not eval_mode else None,
                terminate_on_off_track=not eval_mode,
                terminate_on_stall=not eval_mode,
                tiered_reward=False,
                match_run_py=bool(getattr(args, "match_run_py", False)),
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
    p = argparse.ArgumentParser()
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--episode-seconds", type=float, default=300.0)
    p.add_argument("--eval-episode-seconds", type=float, default=0.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_mpc_aligned")
    p.add_argument("--net-arch", type=str, default="256,256,256,256,256,256")
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--curriculum-start-m", type=float, default=200.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Fine-tune from a saved PPO .zip (obs dim must be 20, MPC-aligned env).",
    )
    p.add_argument(
        "--vecnorm",
        type=str,
        default=None,
        help="VecNormalize .pkl for --load-model (default: vecnormalize.pkl beside the model).",
    )
    p.add_argument(
        "--reset-timesteps",
        action="store_true",
        help="Restart timestep counter when loading weights (default: continue counting).",
    )
    p.add_argument(
        "--match-run-py",
        action="store_true",
        help="Match run.py physics (JONSWAP, gusts, dopri5, 720 s, 10k/5k traj).",
    )
    p.add_argument(
        "--wind-directions",
        type=str,
        default=None,
        help="Comma-separated wind directions for training (default: 12-wind sweep). "
        "Example: -45,-135",
    )
    args = p.parse_args()
    if args.wind_directions:
        train_winds = [float(x.strip()) for x in args.wind_directions.split(",") if x.strip()]
    else:
        train_winds = WIND_12
    args.train_winds = train_winds

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]

    train_env = DummyVecEnv([make_env(args, eval_mode=False) for _ in range(args.n_envs)])
    vecnorm_path = args.vecnorm
    if vecnorm_path is None and args.load_model:
        alt = Path(args.load_model).resolve().parent.parent / "vecnormalize.pkl"
        vecnorm_path = str(alt if alt.exists() else Path(args.load_model).parent / "vecnormalize.pkl")
    if vecnorm_path and Path(vecnorm_path).exists():
        train_env = VecNormalize.load(vecnorm_path, train_env)
        train_env.training = True
        train_env.norm_reward = True
        print("Loaded VecNormalize:", vecnorm_path)
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = build_env(args, eval_mode=True)
    eval_env.obs_rms = train_env.obs_rms

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(save_dir / "best"),
            log_path=str(save_dir / "eval"),
            eval_freq=20_000,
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

    if args.load_model:
        mp = Path(args.load_model)
        if mp.suffix == ".zip":
            mp = mp.with_suffix("")
        model = PPO.load(str(mp), env=train_env, device="cpu")
        model.tensorboard_log = str(save_dir / "tb")
        print("Loaded pretrained model:", mp)
    else:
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
            device="cpu",
            tensorboard_log=str(save_dir / "tb"),
        )
    print(
        "PPO MPC-aligned path %d: %d steps, winds=%s, match_run_py=%s -> %s"
        % (
            args.path_id,
            args.timesteps,
            args.train_winds,
            bool(args.match_run_py),
            save_dir,
        )
    )
    reset_ts = not args.load_model or args.reset_timesteps
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=reset_ts,
    )
    model.save(str(save_dir / "ppo_mpc_aligned_final"))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
