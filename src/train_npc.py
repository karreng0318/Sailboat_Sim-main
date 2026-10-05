#!/usr/bin/env python3
"""Train neural predictive control (short-horizon predictive RL) on path 1.

Rudder-only policy, apparent-wind sail, MPC-aligned observations. Training uses
Euler + predictive open-loop cost; paper eval should use ``eval_mpc_aligned_rl.py``
(dopri5, full loop).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from run_py_physics import DEFAULT_EPISODE_SECONDS, DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_npc_env import SailboatNPCEnv
from train_rl import CurriculumCallback, _full_course_seconds


def make_env(args, *, eval_mode: bool):
    def _f():
        ep = float(args.episode_seconds)
        if eval_mode:
            ep = float(args.eval_episode_seconds)
            if ep <= 0:
                ep = (
                    DEFAULT_EPISODE_SECONDS
                    if args.match_run_py
                    else _full_course_seconds(args.path_id)
                )
        seg = None
        if not eval_mode and args.curriculum:
            seg = float(args.curriculum_start_m)
        # Train: Euler + predictive cost. Eval callback: dopri5, no predictive shaping.
        return Monitor(
            SailboatNPCEnv(
                path_id=args.path_id,
                episode_seconds=ep,
                curriculum_segment_m=seg,
                randomize_wind=not eval_mode and len(args.train_winds) > 1,
                wind_directions_deg=args.train_winds if not eval_mode else args.train_winds[:1],
                terminate_on_off_track=not eval_mode,
                terminate_on_stall=not eval_mode,
                match_run_py=True,
                fast_integrator=not eval_mode,
                traj_points=DEFAULT_TRAJ_POINTS,
                max_traj_points=MAX_CONTROL_TRAJ_POINTS,
                sail_mode="apparent_wind",
                pred_horizon=0 if eval_mode else int(args.pred_horizon),
                pred_weight=0.0 if eval_mode else float(args.pred_weight),
                w_ct=float(args.w_ct),
                w_yaw=float(args.w_yaw),
                w_prog=float(args.w_prog),
                pred_every=int(args.pred_every),
            )
        )

    return _f


def build_eval_env(args):
    venv = DummyVecEnv([make_env(args, eval_mode=True)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    venv.training = False
    venv.norm_reward = False
    return venv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--episode-seconds", type=float, default=300.0)
    p.add_argument("--eval-episode-seconds", type=float, default=480.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_npc_w45")
    p.add_argument("--net-arch", type=str, default="256,256,256,256")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--learning-rate", type=float, default=2.5e-4)
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--curriculum-start-m", type=float, default=400.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--match-run-py", action="store_true", default=True)
    p.add_argument(
        "--wind-directions",
        type=str,
        default="-45",
        help="Comma-separated training winds (default: -45 only).",
    )
    p.add_argument("--pred-horizon", type=int, default=25, help="Open-loop prediction steps.")
    p.add_argument("--pred-weight", type=float, default=0.05, help="Scale on predictive cost.")
    p.add_argument("--pred-every", type=int, default=1, help="Compute predictive cost every N steps.")
    p.add_argument("--w-ct", type=float, default=1.0)
    p.add_argument("--w-yaw", type=float, default=8.0)
    p.add_argument("--w-prog", type=float, default=2.0)
    p.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Optional PPO warm-start (.zip); obs dim must be 20 (MPC-aligned).",
    )
    p.add_argument("--vecnorm", type=str, default=None)
    p.add_argument("--reset-timesteps", action="store_true")
    args = p.parse_args()

    args.train_winds = [float(x.strip()) for x in args.wind_directions.split(",") if x.strip()]
    if not args.train_winds:
        args.train_winds = [-45.0]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]

    train_env = DummyVecEnv([make_env(args, eval_mode=False) for _ in range(args.n_envs)])
    vecnorm_path = args.vecnorm
    if vecnorm_path is None and args.load_model:
        alt = Path(args.load_model).resolve().parent.parent / "vecnormalize.pkl"
        vecnorm_path = str(
            alt if alt.exists() else Path(args.load_model).parent / "vecnormalize.pkl"
        )
    if vecnorm_path and Path(vecnorm_path).exists():
        train_env = VecNormalize.load(vecnorm_path, train_env)
        train_env.training = True
        train_env.norm_reward = True
        print("Loaded VecNormalize:", vecnorm_path)
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = build_eval_env(args)
    eval_env.obs_rms = train_env.obs_rms

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(save_dir / "best"),
            log_path=str(save_dir / "eval"),
            eval_freq=max(10_000, 20_000 // max(args.n_envs, 1)),
            n_eval_episodes=2,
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
            learning_rate=args.learning_rate,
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
        "NPC path %d: steps=%d winds=%s H=%d w_pred=%.3f Euler-train -> %s"
        % (
            args.path_id,
            args.timesteps,
            args.train_winds,
            args.pred_horizon,
            args.pred_weight,
            save_dir,
        )
    )
    reset_ts = (not args.load_model) or args.reset_timesteps
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=reset_ts,
    )
    model.save(str(save_dir / "ppo_npc_final"))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
