#!/usr/bin/env python3
"""Train RL free maneuver waypoints (follow/tack/jibe) → spline → MPC."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from run_py_physics import DEFAULT_EPISODE_SECONDS, DEFAULT_TRAJ_POINTS, MAX_CONTROL_TRAJ_POINTS
from sailboat_rl_maneuver_waypoint_env import SailboatRLManeuverWaypointEnv
from train_rl import CurriculumCallback


def make_env(args, *, eval_mode: bool):
    def _f():
        ep = float(args.episode_seconds)
        if eval_mode:
            ep = float(args.eval_episode_seconds) or DEFAULT_EPISODE_SECONDS
        seg = None
        if not eval_mode and args.curriculum:
            seg = float(args.curriculum_start_m)
        winds = args.train_winds
        return Monitor(
            SailboatRLManeuverWaypointEnv(
                path_id=int(args.eval_path_id if eval_mode else args.path_id),
                path_ids=None if eval_mode else list(args.train_path_ids),
                episode_seconds=ep,
                curriculum_segment_m=seg,
                randomize_wind=not eval_mode and len(winds) > 1,
                wind_directions_deg=winds if not eval_mode else winds[:1],
                terminate_on_off_track=not eval_mode,
                terminate_on_stall=not eval_mode,
                match_run_py=True,
                fast_integrator=not eval_mode,
                traj_points=DEFAULT_TRAJ_POINTS,
                max_traj_points=MAX_CONTROL_TRAJ_POINTS,
                n_waypoints=int(args.n_waypoints),
                n_local_points=int(args.n_local_points),
                plan_period=float(args.plan_period),
                ds_min_m=float(args.ds_min_m),
                ds_max_m=float(args.ds_max_m),
                max_lat_m=float(args.max_lat_m),
                max_target_range_m=float(args.max_target_range_m),
                lookahead_m=tuple(args.lookahead_m),
                run_py_fidelity=True,
                use_predefined_sail=(args.sail_mode == "schedule"),
                sail_mode=str(args.sail_mode),
                rudder_law=str(args.rudder_law),
                smc_lambda=float(args.smc_lambda),
                smc_k=float(args.smc_k),
                smc_phi=float(args.smc_phi),
                smc_ff_gain=float(args.smc_ff_gain),
                smc_cascade=bool(args.smc_cascade),
                smc_lambda_y=float(args.smc_lambda_y),
                smc_lookahead_s=float(args.smc_lookahead_s),
                smc_lookahead_m=args.smc_lookahead_m,
                smc_lookahead_min_m=float(args.smc_lookahead_min_m),
                smc_lookahead_maneuver_m=args.smc_lookahead_maneuver_m,
                smc_n_points=int(args.smc_n_points),
                smc_point_ds_m=float(args.smc_point_ds_m),
                smc_max_heading_offset_deg=float(args.smc_max_heading_offset_deg),
                corridor_lat_m=float(args.corridor_lat_m),
                max_dlat_per_wp_m=float(args.max_dlat_per_wp_m),
                smc_no_go_clamp=bool(args.smc_no_go_clamp),
                smc_tack_corridor_m=float(args.smc_tack_corridor_m),
                gate_unlock_hold_decisions=int(args.gate_unlock_hold),
                smc_action_mode=str(args.smc_action_mode),
                smc_tack_dwell_decisions=int(args.smc_tack_dwell),
                et_smc_sigma=float(args.et_smc_sigma),
                et_smc_tmax=float(args.et_smc_tmax),
                smc_consistent_surface=True,
            )
        )

    return _f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-id", type=int, default=1, help="Default / first train path id")
    p.add_argument(
        "--paths",
        type=str,
        default=None,
        help="Comma-separated train path ids (sampled each reset). Default: --path-id only.",
    )
    p.add_argument(
        "--eval-path-id",
        type=int,
        default=None,
        help="Fixed path for EvalCallback (default: first of --paths / --path-id)",
    )
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument(
        "--reset-timesteps",
        action="store_true",
        default=True,
        help="Reset PPO timestep counter on warm-start (recommended)",
    )
    p.add_argument(
        "--continue-timesteps",
        dest="reset_timesteps",
        action="store_false",
        help="Keep prior timestep count when warm-starting (usually avoid)",
    )
    p.add_argument("--episode-seconds", type=float, default=500.0)
    p.add_argument("--eval-episode-seconds", type=float, default=1400.0)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_maneuver_wp_w135")
    p.add_argument("--net-arch", type=str, default="256,256,256")
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--curriculum-start-m", type=float, default=500.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wind-directions", type=str, default="-135")
    p.add_argument("--n-waypoints", type=int, default=2)
    p.add_argument("--n-local-points", type=int, default=10)
    p.add_argument("--plan-period", type=float, default=5.0)
    p.add_argument("--max-lat-m", type=float, default=25.0)
    p.add_argument("--ds-min-m", type=float, default=12.0)
    p.add_argument("--ds-max-m", type=float, default=35.0)
    p.add_argument("--max-target-range-m", type=float, default=55.0)
    p.add_argument(
        "--lookahead-m",
        type=str,
        default="80,150",
        help="Comma-separated arc distances (m) to sample future path heading vs wind",
    )
    p.add_argument("--load-model", type=str, default=None, help="Warm-start PPO zip (e.g. best/best_model)")
    p.add_argument("--load-vecnorm", type=str, default=None, help="Optional VecNormalize pkl to seed obs stats")
    sail = p.add_mutually_exclusive_group()
    sail.add_argument(
        "--schedule-sail", dest="sail_mode", action="store_const", const="schedule"
    )
    sail.add_argument(
        "--apparent-wind-sail",
        dest="sail_mode",
        action="store_const",
        const="apparent_wind",
    )
    sail.add_argument(
        "--aw-lut-sail", dest="sail_mode", action="store_const", const="aw_lut"
    )
    p.add_argument(
        "--rudder-law",
        type=str,
        default="mpc",
        choices=("mpc", "smc", "et_smc"),
        help="Inner rudder tracker: LinearMPC (default), YawSMC, or event-triggered YawSMC",
    )
    p.add_argument("--smc-lambda", type=float, default=0.3)
    p.add_argument("--smc-k", type=float, default=0.20)
    p.add_argument("--smc-phi", type=float, default=0.30)
    p.add_argument(
        "--smc-ff-gain",
        type=float,
        default=1.0,
        help="scale on model-inversion feedforward (ψ̈d−fr)/gr; 1=full FF+SMC, 0=SMC only",
    )
    p.add_argument(
        "--smc-cascade",
        action="store_true",
        help="cascaded 2nd-order SMC: e_y,e_ψ → r_d → yaw-rate surface",
    )
    p.add_argument(
        "--smc-lambda-y",
        type=float,
        default=0.015,
        help="CTE → yaw-rate gain in cascade mode [rad/s per m]",
    )
    p.add_argument("--smc-lookahead-s", type=float, default=30.0)
    p.add_argument("--smc-lookahead-m", type=float, default=None)
    p.add_argument("--smc-lookahead-min-m", type=float, default=80.0)
    p.add_argument(
        "--smc-lookahead-maneuver-m",
        type=float,
        default=20.0,
        help="LOS range [m] while RL laterals are on (None/<=0 disables the short L)",
    )
    p.add_argument("--smc-n-points", type=int, default=5)
    p.add_argument(
        "--smc-point-ds-m",
        type=float,
        default=50.0,
        help="Fixed Δs [m] between SMC RL laterals",
    )
    p.add_argument("--corridor-lat-m", type=float, default=18.0)
    p.add_argument(
        "--max-dlat-per-wp-m",
        type=float,
        default=8.0,
        help="Max |Δlateral| between consecutive RL waypoints [m]",
    )
    p.add_argument("--smc-max-heading-offset-deg", type=float, default=45.0)
    p.add_argument(
        "--smc-no-go-clamp",
        action="store_true",
        default=True,
        help="hold psi_d on the close-hauled limit instead of inside the no-go",
    )
    p.add_argument("--no-smc-no-go-clamp", dest="smc_no_go_clamp", action="store_false")
    p.add_argument("--smc-tack-corridor-m", type=float, default=40.0)
    p.add_argument("--gate-unlock-hold", type=int, default=8)
    p.add_argument(
        "--smc-action-mode",
        choices=("laterals", "tack", "maneuver", "waypoints"),
        default="laterals",
        help="waypoints: continuous (Δs,lat) like MPC; maneuver: discrete tack/jibe plans",
    )
    p.add_argument("--smc-tack-dwell", type=int, default=8)
    p.add_argument("--et-smc-sigma", type=float, default=0.08)
    p.add_argument("--et-smc-tmax", type=float, default=0.5)
    p.set_defaults(sail_mode="schedule")
    args = p.parse_args()
    if args.smc_lookahead_maneuver_m is not None and float(args.smc_lookahead_maneuver_m) <= 0.0:
        args.smc_lookahead_maneuver_m = None
    args.lookahead_m = tuple(
        float(x.strip()) for x in str(args.lookahead_m).split(",") if x.strip()
    ) or (80.0, 150.0)
    args.train_winds = [float(x.strip()) for x in args.wind_directions.split(",") if x.strip()]
    if not args.train_winds:
        args.train_winds = [-135.0]
    if args.paths:
        args.train_path_ids = [int(x.strip()) for x in args.paths.split(",") if x.strip()]
    else:
        args.train_path_ids = [int(args.path_id)]
    if not args.train_path_ids:
        args.train_path_ids = [1]
    args.path_id = int(args.train_path_ids[0])
    args.eval_path_id = (
        int(args.eval_path_id) if args.eval_path_id is not None else int(args.path_id)
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]

    train_env = DummyVecEnv([make_env(args, eval_mode=False) for _ in range(args.n_envs)])
    if args.load_vecnorm and Path(args.load_vecnorm).exists():
        train_env = VecNormalize.load(str(args.load_vecnorm), train_env)
        train_env.training = True
        train_env.norm_reward = True
    else:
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

    if args.load_model:
        mp = Path(args.load_model)
        mp = mp.with_suffix("") if mp.suffix == ".zip" else mp
        model = PPO.load(str(mp), env=train_env, device="cpu")
        model.ent_coef = args.ent_coef
        model.tensorboard_log = str(save_dir / "tb")
        print("warm-start from", args.load_model)
    else:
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
    if model.tensorboard_log is None:
        model.tensorboard_log = str(save_dir / "tb")
    print(
        "RL maneuver-waypoints: steps=%d winds=%s paths=%s eval_path=%d n_wp=%d "
        "ds=[%.0f,%.0f] range=%.0f lookahead=%s max_lat=%.0fm rudder=%s "
        "dpsi_max=%.0fdeg n_pts=%d pts_ds=%.0fm LAD=%s manL=%s act=%s nogo_clamp=%s "
        "tack_corr=%.0fm gate_hold=%d -> %s"
        % (
            args.timesteps,
            args.train_winds,
            args.train_path_ids,
            args.eval_path_id,
            args.n_waypoints,
            args.ds_min_m,
            args.ds_max_m,
            args.max_target_range_m,
            args.lookahead_m,
            args.max_lat_m,
            args.rudder_law,
            args.smc_max_heading_offset_deg,
            args.smc_n_points,
            args.smc_point_ds_m,
            args.smc_lookahead_m
            if args.smc_lookahead_m is not None
            else "min%.0f/T%.0f" % (args.smc_lookahead_min_m, args.smc_lookahead_s),
            args.smc_lookahead_maneuver_m,
            args.smc_action_mode,
            args.smc_no_go_clamp,
            args.smc_tack_corridor_m,
            args.gate_unlock_hold,
            save_dir,
        )
    )
    # Always prefer resetting the timestep counter on warm-start; continuing
    # the old counter historically broke EvalCallback / logging (v6).
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=bool(args.reset_timesteps),
    )
    model.save(str(save_dir / "ppo_maneuver_wp_final"))
    train_env.save(str(save_dir / "vecnormalize.pkl"))
    print("saved ->", save_dir)


if __name__ == "__main__":
    main()
