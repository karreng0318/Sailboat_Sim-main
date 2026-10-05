#!/usr/bin/env python3
"""Train PPO (default) RL policy for sailboat path following."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from generate_global_traj import generate_global_trajectory
from run_py_physics import DEFAULT_EPISODE_SECONDS, DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from path_guidance import downsample_trajectory, estimate_loop_duration_seconds
from sailboat_gym_env import SailboatGymEnv

ALGORITHMS = {
    "ppo": PPO,
    "a2c": A2C,
    "sac": SAC,
    "td3": TD3,
}

# 12 compass headings: 0°, 30°, …, 330°
WIND_DIRECTIONS_12_DEG = tuple(float(30 * i) for i in range(12))


class CurriculumCallback(BaseCallback):
    """Grow the trainable path segment over training: short leg first, full loop later.

    The boat learns to simply sail forward and follow a line on a short OPEN segment,
    then the segment grows until it trains on the full reference path. The new length is
    pushed to every env and applied at their next reset() (never mid-episode).
    """

    def __init__(
        self,
        vec_env,
        total_timesteps: int,
        start_m: float = 200.0,
        end_m: float = 1600.0,
        grow_start_frac: float = 0.12,
        full_frac: float = 0.6,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.vec_env = vec_env
        self.total = max(1, int(total_timesteps))
        self.start_m = float(start_m)
        self.end_m = float(end_m)
        self.grow_start_frac = float(grow_start_frac)
        self.full_frac = float(full_frac)
        self._last = "uninit"

    def _segment_for(self, p: float):
        if p >= self.full_frac:
            return None  # full closed loop
        if p <= self.grow_start_frac:
            return self.start_m
        span = (p - self.grow_start_frac) / (self.full_frac - self.grow_start_frac)
        seg = self.start_m + span * (self.end_m - self.start_m)
        return float(round(seg / 100.0) * 100.0)  # quantise to limit reloads

    def _on_training_start(self) -> None:
        self.vec_env.env_method("set_curriculum_segment_m", self.start_m)
        self._last = self.start_m
        if self.verbose:
            print("[curriculum] start segment = %.0f m" % self.start_m)

    def _on_step(self) -> bool:
        seg = self._segment_for(self.num_timesteps / self.total)
        if seg != self._last:
            self.vec_env.env_method("set_curriculum_segment_m", seg)
            self._last = seg
            if self.verbose:
                print(
                    "[curriculum] t=%d  segment=%s"
                    % (self.num_timesteps, "FULL loop" if seg is None else "%.0f m" % seg)
                )
        return True


def _parse_wind_directions(s: str | None) -> tuple[float, ...] | None:
    if s is None or not str(s).strip():
        return None
    return tuple(float(x.strip()) for x in str(s).split(",") if x.strip())


def _full_course_seconds(path_id: int, max_traj_points: int = 800) -> float:
    traj, _, _ = generate_global_trajectory(path_selected=path_id, N=2000)
    traj = downsample_trajectory(np.asarray(traj)[:, :2], max_traj_points)
    return estimate_loop_duration_seconds(traj, speed_mps=1.2, margin=1.25)


def build_env_kwargs(args: argparse.Namespace, *, for_eval: bool = False) -> dict:
    wind_dirs = _parse_wind_directions(getattr(args, "wind_directions", None))
    if wind_dirs is None and not for_eval:
        wind_dirs = WIND_DIRECTIONS_12_DEG

    randomize = bool(getattr(args, "randomize_wind", True)) and not for_eval
    seg = getattr(args, "curriculum_segment_m", None)
    if for_eval:
        seg = getattr(args, "eval_segment_m", None)

    if for_eval:
        ep_s = getattr(args, "eval_episode_seconds", 0.0)
        if ep_s is None or float(ep_s) <= 0:
            if getattr(args, "match_run_py", False):
                ep_s = DEFAULT_EPISODE_SECONDS
            else:
                ep_s = _full_course_seconds(args.path_id)
    else:
        ep_s = args.episode_seconds

    match_run_py = bool(getattr(args, "match_run_py", False))
    traj_pts = DEFAULT_TRAJ_POINTS if match_run_py else 2000
    max_traj = MAX_CONTROL_TRAJ_POINTS if match_run_py else 800

    return dict(
        path_id=args.path_id,
        traj_points=traj_pts,
        max_traj_points=max_traj,
        episode_seconds=float(ep_s),
        sim_waves=args.waves and not match_run_py,
        curriculum_segment_m=seg,
        randomize_wind=randomize,
        wind_mode=getattr(args, "wind_mode", "discrete"),
        wind_directions_deg=wind_dirs if randomize else None,
        wind_dir_spread_deg=getattr(args, "wind_dir_spread", 90.0),
        wind_strength_jitter=0.0 if match_run_py else getattr(args, "wind_strength_jitter", 0.2),
        wind_shift_during_episode=(
            getattr(args, "wind_shift", False) and not for_eval and not match_run_py
        ),
        wind_shift_rate_deg_per_s=getattr(args, "wind_shift_rate", 0.5),
        tacking_guidance=bool(getattr(args, "tacking_guidance", True)),
        max_cross_track=float(getattr(args, "max_cross_track", 55.0)),
        objective=str(getattr(args, "objective", "path")),
        reward_mode=str(getattr(args, "reward_mode", "track")),
        tiered_reward=bool(getattr(args, "tiered_reward", True)),
        mark_radius=float(getattr(args, "mark_radius", 25.0)),
        terminate_on_off_track=not for_eval,
        terminate_on_stall=not for_eval,
        match_run_py=match_run_py,
    )


def main():
    parser = argparse.ArgumentParser(description="Train RL sailboat controller.")
    parser.add_argument("--algo", choices=list(ALGORITHMS.keys()), default="ppo")
    parser.add_argument(
        "--tacking-guidance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hand the policy a feasible close-hauled tack heading when the path points "
        "into the no-go cone (upwind zig-zag). Use --no-tacking-guidance to ablate.",
    )
    parser.add_argument(
        "--max-cross-track",
        type=float,
        default=55.0,
        help="Off-track termination distance [m] during training. Raise it to let the boat "
        "swing wide on a tack without the episode being killed.",
    )
    parser.add_argument(
        "--objective",
        choices=["path", "marks"],
        default="path",
        help="'path' = cross-track path following; 'marks' = round waypoints in order with a "
        "VMG-to-mark reward so the agent learns to tack on its own (Option A).",
    )
    parser.add_argument(
        "--mark-radius",
        type=float,
        default=25.0,
        help="Capture radius [m] for a mark in --objective marks mode.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["track", "vmg"],
        default="track",
        help="'track' = legacy cross-track + heading-alignment shaping; 'vmg' = velocity-made-"
        "good-along-course reward with a soft cross-track band so the agent learns to tack.",
    )
    parser.add_argument(
        "--tiered-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="MPC-style tiered reward: bonus when tracking is tight, extra penalty when errors "
        "are excessively large. Use --no-tiered-reward for the baseline ablation.",
    )
    parser.add_argument("--timesteps", type=int, default=800_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument(
        "--path-id",
        type=int,
        default=1,
        help="generate_global_traj preset (1–4 B-splines, 7–12 open probes)",
    )
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=300.0,
        help="Training episode length [s]; each reset samples one of 12 wind directions",
    )
    parser.add_argument(
        "--eval-episode-seconds",
        type=float,
        default=0.0,
        help="Eval episode length [s]; 0 = auto from path length",
    )
    parser.add_argument(
        "--curriculum-segment-m",
        type=float,
        default=0.0,
        help="Train on first N m only (0 = full reference loop)",
    )
    parser.add_argument(
        "--eval-segment-m",
        type=float,
        default=0.0,
        help="Eval path cap in metres (0 = full reference path)",
    )
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Grow the trainable path from a short segment to the full loop during training.",
    )
    parser.add_argument("--curriculum-start-m", type=float, default=200.0)
    parser.add_argument(
        "--net-arch",
        type=str,
        default="256,256",
        help="Hidden layer sizes for the MLP, comma-separated (e.g. '256,256,256').",
    )
    parser.add_argument("--waves", action="store_true")
    parser.add_argument(
        "--match-run-py",
        action="store_true",
        help="Match run.py physics: JONSWAP waves, OU gusts, water current, dopri5, "
        "720 s episodes, 10k/5k trajectory resolution.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="rl_models")
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Resume/fine-tune from a saved .zip (e.g. best/best_model.zip or checkpoints/...). "
        "Observation dim, action space, and net_arch must match training.",
    )
    parser.add_argument(
        "--vecnorm",
        type=str,
        default=None,
        help="VecNormalize stats .pkl paired with --load-model (default: vecnormalize.pkl next to the model).",
    )
    parser.add_argument(
        "--reset-timesteps",
        action="store_true",
        help="With --load-model, restart the timestep counter (weights kept). Default: continue counting.",
    )
    parser.add_argument(
        "--randomize-wind",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--wind-directions",
        type=str,
        default=",".join(str(int(d)) for d in WIND_DIRECTIONS_12_DEG),
    )
    parser.add_argument("--wind-mode", choices=("discrete", "spread", "full"), default="discrete")
    parser.add_argument("--wind-dir-spread", type=float, default=90.0)
    parser.add_argument("--wind-strength-jitter", type=float, default=0.2)
    parser.add_argument("--wind-shift", action="store_true")
    parser.add_argument("--wind-shift-rate", type=float, default=0.5)
    args = parser.parse_args()
    if args.curriculum_segment_m <= 0:
        args.curriculum_segment_m = None
    if args.eval_segment_m <= 0:
        args.eval_segment_m = None

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_kwargs = build_env_kwargs(args, for_eval=False)
    eval_kwargs = build_env_kwargs(args, for_eval=True)

    print("Training setup:")
    print("  PPO + VecNormalize, %d parallel envs" % args.n_envs)
    print("  Episode: %.0f s (%.0f steps @ 0.1 s)" % (args.episode_seconds, args.episode_seconds / 0.1))
    print("  Wind: 12 directions, new heading each episode reset")
    print("  Trajectory path_id=%d" % args.path_id)
    if getattr(args, "match_run_py", False):
        print("  Physics: run.py matched (JONSWAP + gusts + dopri5, traj %d->%d)"
              % (DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS))
    print("  Path: %s" % ("full loop" if not train_kwargs.get("curriculum_segment_m") else "%.0f m segment" % train_kwargs["curriculum_segment_m"]))
    print("  Eval during train: %.0f s, full path, fixed nominal wind" % eval_kwargs["episode_seconds"])

    train_env = make_vec_env(
        SailboatGymEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=train_kwargs,
        vec_env_cls=DummyVecEnv,
        monitor_dir=str(save_dir / "monitor"),
        wrapper_class=Monitor,
    )
    vecnorm_path = args.vecnorm
    if vecnorm_path is None and args.load_model:
        vecnorm_path = str(Path(args.load_model).parent / "vecnormalize.pkl")
    if vecnorm_path and Path(vecnorm_path).exists():
        train_env = VecNormalize.load(vecnorm_path, train_env)
        train_env.training = True
        train_env.norm_reward = True
        print("  Loaded VecNormalize:", vecnorm_path)
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = make_vec_env(
        SailboatGymEnv,
        n_envs=1,
        seed=args.seed + 1000,
        env_kwargs=eval_kwargs,
        vec_env_cls=DummyVecEnv,
        wrapper_class=Monitor,
    )
    eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)
    eval_env.obs_rms = train_env.obs_rms

    hidden = [int(x.strip()) for x in str(args.net_arch).split(",") if x.strip()]
    print("  MLP hidden layers: %s" % hidden)

    AlgoCls = ALGORITHMS[args.algo]
    if args.load_model:
        mp = Path(args.load_model)
        if mp.suffix == ".zip":
            mp = mp.with_suffix("")
        model = AlgoCls.load(str(mp), env=train_env)
        print("  Loaded pretrained model:", mp)
    else:
        common = dict(
            policy="MlpPolicy",
            env=train_env,
            verbose=1,
            learning_rate=2.5e-4,
            gamma=0.995,
            seed=args.seed,
            tensorboard_log=str(save_dir / "tb"),
        )
        if args.algo == "ppo":
            policy_kwargs = dict(net_arch=dict(pi=list(hidden), vf=list(hidden)))
            model = AlgoCls(
                **common,
                batch_size=256,
                n_steps=1024,
                n_epochs=10,
                ent_coef=args.ent_coef,
                policy_kwargs=policy_kwargs,
            )
        elif args.algo == "a2c":
            policy_kwargs = dict(net_arch=dict(pi=list(hidden), vf=list(hidden)))
            model = AlgoCls(**common, n_steps=32, policy_kwargs=policy_kwargs)
        else:
            policy_kwargs = dict(net_arch=list(hidden))
            model = AlgoCls(
                **common,
                batch_size=256,
                buffer_size=100_000,
                learning_starts=5_000,
                policy_kwargs=policy_kwargs,
            )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // args.n_envs, 1),
        save_path=str(save_dir / "checkpoints"),
        name_prefix=f"{args.algo}_sailboat",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(save_dir / "best"),
        log_path=str(save_dir / "eval"),
        eval_freq=max(25_000 // args.n_envs, 1),
        n_eval_episodes=1,
        deterministic=True,
    )

    callbacks = [checkpoint_cb, eval_cb]
    if args.curriculum:
        # Set the start segment now so the very first rollout (env reset happens inside
        # _setup_learn, before on_training_start) already uses the short curriculum leg.
        train_env.env_method("set_curriculum_segment_m", args.curriculum_start_m)
        callbacks.append(
            CurriculumCallback(
                train_env,
                total_timesteps=args.timesteps,
                start_m=args.curriculum_start_m,
            )
        )
        print("  Curriculum: %.0f m segment -> full loop over training" % args.curriculum_start_m)

    reset_ts = not args.load_model or args.reset_timesteps
    print(
        "Training %s for %d timesteps -> %s%s"
        % (
            args.algo.upper(),
            args.timesteps,
            save_dir,
            "" if reset_ts else " (continuing timestep count)",
        )
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        reset_num_timesteps=reset_ts,
    )

    final_path = save_dir / f"{args.algo}_sailboat_final"
    model.save(str(final_path))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("Saved model: %s.zip" % final_path)
    print("Saved VecNormalize: %s" % (save_dir / "vecnormalize.pkl"))

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
