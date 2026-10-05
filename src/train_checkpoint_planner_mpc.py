#!/usr/bin/env python3
"""Train checkpoint-split RL planner with MPC tracker."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from run_py_physics import DEFAULT_EPISODE_SECONDS, DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_checkpoint_planner_mpc_env import SailboatCheckpointPlannerMPCEnv
from train_rl import CurriculumCallback


def make_env(args, *, eval_mode: bool):
    def _f():
        ep = float(args.episode_seconds)
        if eval_mode:
            ep = float(args.eval_episode_seconds) or DEFAULT_EPISODE_SECONDS
        seg = None
        if not eval_mode and args.curriculum:
            seg = float(args.curriculum_start_m)
        return Monitor(
            SailboatCheckpointPlannerMPCEnv(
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
                n_checkpoints=int(args.n_checkpoints),
                capture_m=float(args.capture_m),
                plan_period=float(args.plan_period),
                n_waypoints=int(args.n_waypoints),
                waypoint_spacing_m=float(args.waypoint_spacing),
                max_lat_offset_m=float(args.max_lat_m),
                run_py_fidelity=True,
                use_predefined_sail=bool(args.schedule_sail),
                sail_mode="schedule" if args.schedule_sail else "apparent_wind",
            )
        )

    return _f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--episode-seconds", type=float, default=400.0)
    p.add_argument("--eval-episode-seconds", type=float, default=720.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_cp_planner_mpc_w45")
    p.add_argument("--net-arch", type=str, default="256,256,256")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--curriculum-start-m", type=float, default=500.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wind-directions", type=str, default="-45")
    p.add_argument("--n-checkpoints", type=int, default=6)
    p.add_argument("--capture-m", type=float, default=30.0)
    p.add_argument("--plan-period", type=float, default=5.0)
    p.add_argument("--n-waypoints", type=int, default=4)
    p.add_argument("--waypoint-spacing", type=float, default=20.0)
    p.add_argument("--max-lat-m", type=float, default=50.0)
    p.add_argument("--schedule-sail", action="store_true", default=True)
    p.add_argument("--apparent-wind-sail", dest="schedule_sail", action="store_false")
    args = p.parse_args()
    args.train_winds = [float(x.strip()) for x in args.wind_directions.split(",") if x.strip()]
    if not args.train_winds:
        args.train_winds = [-45.0]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]

    train_env = DummyVecEnv([make_env(args, eval_mode=False) for _ in range(args.n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    eval_env = DummyVecEnv([make_env(args, eval_mode=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False
    eval_env.obs_rms = train_env.obs_rms

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(save_dir / "best"),
            log_path=str(save_dir / "eval"),
            eval_freq=max(5_000, 10_000 // max(args.n_envs, 1)),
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

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=2.5e-4,
        n_steps=1024,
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
        "CP planner→MPC: steps=%d winds=%s n_cp=%d -> %s"
        % (args.timesteps, args.train_winds, args.n_checkpoints, save_dir)
    )
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    model.save(str(save_dir / "ppo_cp_planner_mpc_final"))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
