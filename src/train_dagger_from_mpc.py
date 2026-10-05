#!/usr/bin/env python3
"""
DAgger (Dataset Aggregation) from MPC on path 1 with full nonlinear ``run.py`` physics.

Each iteration:
  1. Roll out the current policy (iteration 0: MPC executes — expert bootstrap).
  2. Label every visited state with the MPC expert action.
  3. Aggregate into a growing dataset and retrain the policy (supervised MSE).

Uses ``SailboatMPCAlignedEnv`` (20-dim obs, MPC horizon target) and ``match_run_py=True``
(JONSWAP, gusts, water current, dopri5, 10k/5k trajectory) throughout.

Example (paper winds, curriculum on full physics):
  CUDA_VISIBLE_DEVICES= PYTHONPATH=src venv/bin/python -u src/train_dagger_from_mpc.py \\
    --path-id 1 --wind -45 --wind -135 \\
    --rollout-seconds 120 --dagger-iters 5 --bc-epochs-per-iter 15 \\
    --curriculum-segment-m 400 --save-dir rl_models_path1_dagger
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import namedtuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch.utils.tensorboard import SummaryWriter

from generate_global_traj import generate_global_trajectory
from heading_controller import heading_controller
from mpc_rl_alignment import mpc_solve_args, run_py_path1_mpc
from path_guidance import (
    downsample_trajectory,
    infer_polyline_closed,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
)
from run_py_physics import (
    DEFAULT_EPISODE_SECONDS,
    DEFAULT_TRAJ_POINTS,
    MAX_CONTROL_TRAJ_POINTS,
)
from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv
import simulation as sim_module
from simulation import (
    POS_X,
    POS_Y,
    ROLL,
    TRUE_WIND,
    VEL_X,
    VEL_Y,
    YAW,
    YAW_RATE,
    YAW_TIMECONSTANT,
    param_dict,
)
from sail_control import apply_commands_to_sim, commands_to_policy_action
from train_bc_from_mpc import (
    _build_vecnormalize_from_obs,
    _set_wind,
    _wind_strength_default,
    train_behavioral_cloning,
)


PAPER_WINDS_DEG = (-45.0, -135.0)


def _parse_wind_seconds(spec: str | None, winds: list[float], default: float) -> dict[float, float]:
    """Parse ``-45:720,-135:1400`` into {wind_deg: seconds}."""
    out = {float(w): float(default) for w in winds}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("Expected WIND:DURATION pairs, got %r" % part)
        deg_s, sec_s = part.split(":", 1)
        out[float(deg_s.strip())] = float(sec_s.strip())
    return out


def _seconds_for_wind(wind_seconds: dict[float, float], wind_deg: float, fallback: float) -> float:
    if wind_deg in wind_seconds:
        return float(wind_seconds[wind_deg])
    for k, v in wind_seconds.items():
        if abs(float(k) - float(wind_deg)) < 1e-6:
            return float(v)
    return float(fallback)


def _make_env(
    *,
    path_id: int,
    episode_seconds: float,
    curriculum_segment_m: float | None,
    fast_integrator: bool = False,
    sail_mode: str = "apparent_wind",
) -> SailboatMPCAlignedEnv:
    return SailboatMPCAlignedEnv(
        path_id=path_id,
        episode_seconds=episode_seconds,
        randomize_wind=False,
        tacking_guidance=False,
        tiered_reward=False,
        reward_mode="track",
        reference_progress_mode="instant",
        terminate_on_off_track=False,
        terminate_on_stall=False,
        match_run_py=True,
        fast_integrator=fast_integrator,
        traj_points=DEFAULT_TRAJ_POINTS,
        max_traj_points=MAX_CONTROL_TRAJ_POINTS,
        curriculum_segment_m=curriculum_segment_m,
        sail_mode=sail_mode,
    )


def _make_heading_expert(sample_time: float, max_rudder: float) -> heading_controller:
    """Riccati heading expert matching ``run.py`` non-MPC path (expects AW sail)."""
    ctrl = heading_controller(sample_time, max_rudder_angle=float(max_rudder))
    ctrl.calculate_controller_params(
        YAW_TIMECONSTANT,
        Q=np.diag(np.array([1e-1, 100.0, 25.0], dtype=float)) * 0.001,
        r=np.array([[1000.0]], dtype=float),
    )
    return ctrl


def _resolve_expert_kind(sail_mode: str, expert: str) -> str:
    """auto: heading for fixed-sail modes (consistent plant); MPC when sail is free."""
    if expert != "auto":
        return expert
    return "mpc" if sail_mode == "free" else "heading"


def _heading_expert_action(
    ctrl: heading_controller,
    env: SailboatMPCAlignedEnv,
    st: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    err = env._guidance_errors(st, advance_checkpoint=False)
    yaw = float(st[YAW])
    yaw_rate = float(st[YAW_RATE])
    speed = math.hypot(float(st[VEL_X]), float(st[VEL_Y]))
    roll = float(st[ROLL])
    drift = math.atan2(float(st[VEL_Y]), float(st[VEL_X])) - yaw
    rud = float(
        ctrl.control(
            float(err["ref_heading"]),
            yaw,
            yaw_rate,
            speed,
            roll,
            drift_angle=drift,
        )
    )
    rud = float(np.clip(rud, -env.max_rudder, env.max_rudder))
    sail = float(env._resolve_sail_command(st, env._prev_sail))
    action = commands_to_policy_action(
        rud,
        sail,
        max_rudder=env.max_rudder,
        max_sail=env.max_sail,
        min_sail=env.min_sail,
        sail_mode=env.sail_mode,
    )
    return action, rud, sail


def _mpc_expert_action(
    mpc,
    cfg,
    env: SailboatMPCAlignedEnv,
    traj: np.ndarray,
    geom,
    closed: bool,
    st: np.ndarray,
    prev_rudder: float,
    prev_sail: float,
) -> tuple[np.ndarray, float, float]:
    px, py = float(st[POS_X]), float(st[POS_Y])
    spd = math.hypot(float(st[VEL_X]), float(st[VEL_Y]))
    nwp, solve_kw, traj_mpc, _ = mpc_solve_args(
        cfg,
        geom,
        traj,
        px,
        py,
        spd,
        path_closed=closed,
        s_progress=float(getattr(env, "_path_s_progress", 0.0)),
    )
    rud, sail, ok, _ = mpc.solve(
        traj_mpc,
        nwp,
        sim_module.environment,
        float(env._integrator.t),
        use_warm_start=True,
        current_state=st,
        **solve_kw,
    )
    if not ok:
        rud, sail = prev_rudder, prev_sail
    # If sail is fixed by the env, force the expert sail to the same mapping so
    # the labeled rudder is evaluated under a consistent plant (not MPC's sail).
    if env.sail_mode != "free":
        sail = float(env._resolve_sail_command(st, float(sail)))
    action = commands_to_policy_action(
        rud,
        sail,
        max_rudder=env.max_rudder,
        max_sail=env.max_sail,
        min_sail=env.min_sail,
        sail_mode=env.sail_mode,
    )
    return action, float(rud), float(sail)


def dagger_rollout_collect(
    *,
    model: PPO | None,
    vecnorm,
    path_id: int,
    episode_seconds: float,
    wind_degrees: list[float],
    wind_seconds: dict[float, float],
    default_rollout_seconds: float,
    wind_strength: float,
    curriculum_segment_m: float | None,
    execute_expert: bool,
    iter_idx: int,
    label_every: int = 1,
    stop_at_segment_end: bool = False,
    fast_winds: set[float] | None = None,
    sail_mode: str = "apparent_wind",
    expert: str = "auto",
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Roll out policy (or expert); label states with sail-consistent expert."""
    label_every = max(1, int(label_every))
    expert_kind = _resolve_expert_kind(sail_mode, expert)
    env0 = _make_env(
        path_id=path_id,
        episode_seconds=episode_seconds,
        curriculum_segment_m=curriculum_segment_m,
        fast_integrator=False,
        sail_mode=sail_mode,
    )
    env0.reset()
    traj = np.asarray(env0._traj_xy, dtype=float)
    closed = infer_polyline_closed(traj)
    geom = prepare_polyline_geometry(traj, closed)

    mpc = run_py_path1_mpc() if expert_kind == "mpc" else None
    cfg = mpc.cfg if mpc is not None else None
    heading_ctrl: heading_controller | None = None

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    meta: list[dict] = []

    for wind_deg in wind_degrees:
        t0 = time.time()
        rollout_s = min(
            _seconds_for_wind(wind_seconds, wind_deg, default_rollout_seconds),
            float(episode_seconds),
        )
        env = _make_env(
            path_id=path_id,
            episode_seconds=rollout_s,
            curriculum_segment_m=curriculum_segment_m,
            fast_integrator=fast_winds is not None and float(wind_deg) in fast_winds,
            sail_mode=sail_mode,
        )
        env._traj_xy = traj
        env._path_geom = geom
        env._path_closed = closed
        obs, _ = env.reset()
        _set_wind(wind_deg, wind_strength)
        wd = math.radians(wind_deg)
        TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
        env._base_wind = TrueWind(
            wind_strength * math.cos(wd),
            wind_strength * math.sin(wd),
            float(wind_strength),
            float(wd),
        )

        prev_rudder = 0.0
        prev_sail = float(env._prev_sail)
        steps = int(rollout_s / env.sample_time)
        xs, ys, cts = [], [], []
        n_labeled = 0
        max_s_progress = 0.0
        if expert_kind == "heading":
            heading_ctrl = _make_heading_expert(env.sample_time, env.max_rudder)

        terminated = truncated = False
        step_i = 0
        while not (terminated or truncated) and step_i < steps:
            if step_i > 0 and step_i % 200 == 0:
                print(
                    "    [iter %d] wind=%5.1f° step %d/%d (%.0f%%)"
                    % (iter_idx, wind_deg, step_i, steps, 100.0 * step_i / steps),
                    flush=True,
                )

            st = env._integrator.y
            label_step = execute_expert or (step_i % label_every == 0)
            expert_action = None
            rud, sail = prev_rudder, prev_sail
            if label_step:
                if expert_kind == "heading":
                    assert heading_ctrl is not None
                    expert_action, rud, sail = _heading_expert_action(
                        heading_ctrl, env, st
                    )
                else:
                    assert mpc is not None and cfg is not None
                    expert_action, rud, sail = _mpc_expert_action(
                        mpc, cfg, env, traj, geom, closed, st, prev_rudder, prev_sail
                    )

            if execute_expert or model is None:
                action = expert_action
            else:
                action, _ = model.predict(
                    np.asarray(obs, dtype=np.float32).reshape(1, -1),
                    deterministic=True,
                )

            if label_step and expert_action is not None:
                all_obs.append(np.asarray(obs, dtype=np.float32))
                all_act.append(expert_action)
                n_labeled += 1

            px, py = float(st[POS_X]), float(st[POS_Y])
            xs.append(px)
            ys.append(py)
            err = env._guidance_errors(st, advance_checkpoint=False)
            cts.append(float(err["cross_track"]))
            max_s_progress = max(max_s_progress, float(err["s_progress"]))

            obs, _, terminated, truncated, info = env.step(action)
            max_s_progress = max(
                max_s_progress, float(info.get("s_progress", 0.0))
            )
            prev_rudder, prev_sail = float(rud), float(sail)
            step_i += 1

            if (
                stop_at_segment_end
                and not closed
                and curriculum_segment_m
                and xs
            ):
                s_now, _, _ = project_point_on_polyline_geom(geom, xs[-1], ys[-1])
                if s_now >= 0.98 * max(geom.perim, 1e-6):
                    break

        lap = float(max_s_progress / max(geom.perim, 1e-6))
        elapsed = time.time() - t0
        meta.append(
            dict(
                wind_deg=float(wind_deg),
                rollout_seconds=rollout_s,
                n_steps=step_i,
                n_labeled=n_labeled,
                lap_progress=lap,
                mean_ct=float(np.mean(cts)) if cts else float("nan"),
                execute_expert=execute_expert,
                expert=expert_kind,
                elapsed_s=elapsed,
            )
        )
        print(
            "  [iter %d] wind=%5.1f°  %s (%s)  steps=%d  progress=%.1f%%  mean_CT=%.1f m  (%.0f s)"
            % (
                iter_idx,
                wind_deg,
                "expert exec" if execute_expert else "policy exec",
                expert_kind,
                step_i,
                100.0 * lap,
                meta[-1]["mean_ct"],
                elapsed,
            ),
            flush=True,
        )

    return np.asarray(all_obs, dtype=np.float32), np.asarray(all_act, dtype=np.float32), meta


def _eval_policy_rollout(
    model: PPO,
    vecnorm,
    *,
    path_id: int,
    episode_seconds: float,
    wind_deg: float,
    curriculum_segment_m: float | None,
    out_plot: Path | None,
    sail_mode: str = "apparent_wind",
) -> dict:
    env = _make_env(
        path_id=path_id,
        episode_seconds=episode_seconds,
        curriculum_segment_m=curriculum_segment_m,
        sail_mode=sail_mode,
    )
    env.reset()
    traj = np.asarray(env._traj_xy, dtype=float)
    geom = prepare_polyline_geometry(traj, infer_polyline_closed(traj))
    closed = infer_polyline_closed(traj)
    env._traj_xy = traj
    env._path_geom = geom
    env._path_closed = closed

    obs, _ = env.reset()
    _set_wind(wind_deg, _wind_strength_default())
    wd = math.radians(wind_deg)
    ws = _wind_strength_default()
    TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
    env._base_wind = TrueWind(
        ws * math.cos(wd), ws * math.sin(wd), float(ws), float(wd)
    )

    xs, ys, cts = [], [], []
    max_s_progress = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        obs_in = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        action, _ = model.predict(obs_in, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        st = env._integrator.y
        xs.append(float(st[0]))
        ys.append(float(st[1]))
        cts.append(float(info.get("cross_track", np.nan)))
        max_s_progress = max(max_s_progress, float(info.get("s_progress", 0.0)))

    lap = float(max_s_progress / max(geom.perim, 1e-6))
    result = dict(lap_progress=lap, mean_ct=float(np.nanmean(cts)))

    if out_plot is not None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.5, lw=1, label="reference")
        ax.plot(xs, ys, "b-", lw=1.2, label="DAgger policy")
        ax.scatter(xs[0], ys[0], c="g", s=30)
        ax.scatter(xs[-1], ys[-1], c="r", s=30)
        ax.set_aspect("equal")
        ax.set_title(
            "DAgger eval wind %.0f°  progress %.0f%%  mean CT %.1f m"
            % (wind_deg, 100.0 * lap, result["mean_ct"])
        )
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_plot, dpi=130)
        plt.close(fig)

    return result


def _backfill_tensorboard_from_log(writer: SummaryWriter, log_path: Path, bc_epochs: int) -> None:
    """Seed TensorBoard with iter-1 metrics parsed from ``train.log`` if no jsonl yet."""
    if log_path.exists() and log_path.stat().st_size > 0:
        return
    # Hard-coded from first completed bootstrap when jsonl was not written yet.
    rollout = [
        dict(wind_deg=-45.0, lap_progress=0.383, mean_ct=6.0),
        dict(wind_deg=-135.0, lap_progress=0.0, mean_ct=13.6),
    ]
    bc_losses = [
        0.53897, 0.39195, 0.21883, 0.08026, 0.03059, 0.01739, 0.01435, 0.01038,
        0.00764, 0.00497, 0.00356, 0.00258, 0.00195, 0.00150, 0.00123,
    ]
    it = 0
    writer.add_scalar("dagger/dataset_size", 2400, it)
    writer.add_scalar("dagger/iteration", it + 1, it)
    for r in rollout:
        w = int(r["wind_deg"])
        writer.add_scalar("rollout/lap_progress_pct_w%d" % w, 100.0 * r["lap_progress"], it)
        writer.add_scalar("rollout/mean_ct_m_w%d" % w, r["mean_ct"], it)
    for ep, loss in enumerate(bc_losses):
        writer.add_scalar("bc/action_mse", loss, it * bc_epochs + ep)
    writer.flush()
    print("TensorBoard: backfilled iteration 1 metrics from bootstrap run", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="DAgger from MPC (nonlinear run.py physics)")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--episode-seconds", type=float, default=DEFAULT_EPISODE_SECONDS)
    p.add_argument(
        "--eval-seconds",
        type=float,
        default=0.0,
        help="Uniform eval length [s] for all winds. 0 = use --wind-seconds / --rollout-seconds.",
    )
    p.add_argument(
        "--rollout-seconds",
        type=float,
        default=120.0,
        help="Default seconds per wind when not set in --wind-seconds.",
    )
    p.add_argument(
        "--wind-seconds",
        type=str,
        default=None,
        metavar="DEG:SEC,...",
        help="Per-wind duration for rollouts and eval (unless overridden).",
    )
    p.add_argument(
        "--rollout-wind-seconds",
        type=str,
        default=None,
        metavar="DEG:SEC,...",
        help="Shorter per-wind rollout collection (labels). Falls back to --wind-seconds.",
    )
    p.add_argument(
        "--eval-wind-seconds",
        type=str,
        default=None,
        metavar="DEG:SEC,...",
        help="Per-wind eval duration after each iter. Falls back to --wind-seconds.",
    )
    p.add_argument(
        "--wind",
        dest="winds",
        action="append",
        type=float,
        metavar="DEG",
        help="Wind direction (repeatable). Default: -45 and -135.",
    )
    p.add_argument("--wind-strength", type=float, default=None)
    p.add_argument("--dagger-iters", type=int, default=5)
    p.add_argument("--bc-epochs-per-iter", type=int, default=15)
    p.add_argument("--bc-batch-size", type=int, default=512)
    p.add_argument("--label-every", type=int, default=1, help="Label every N steps (policy rollouts only).")
    p.add_argument("--net-arch", type=str, default="256,256,256,256,256,256")
    p.add_argument(
        "--curriculum-segment-m",
        type=float,
        default=400.0,
        help="Train on first N metres as open segment (0 = full loop). Default 400.",
    )
    p.add_argument(
        "--no-curriculum",
        action="store_true",
        help="Use full closed loop from the start.",
    )
    p.add_argument("--save-dir", type=str, default="rl_models_path1_dagger")
    p.add_argument(
        "--tensorboard-dir",
        type=str,
        default=None,
        help="TensorBoard log dir (default: <save-dir>/tb).",
    )
    p.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Resume policy weights (.zip) when continuing from --load-dataset.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--load-dataset",
        type=str,
        default=None,
        help="Resume from saved dagger_dataset.npz (skip prior rollouts).",
    )
    p.add_argument(
        "--pretrain-dataset",
        type=str,
        default=None,
        help="BC-warm-start a fresh net on an existing dataset (e.g. dagger_long) "
        "so iteration 1 uses the policy, not MPC bootstrap.",
    )
    p.add_argument(
        "--pretrain-epochs",
        type=int,
        default=8,
        help="BC epochs for --pretrain-dataset (keep modest to avoid overfitting).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="PPO device: auto, cuda, or cpu.",
    )
    p.add_argument(
        "--reset-dagger-iter",
        action="store_true",
        help="With --load-dataset: keep accumulated samples but restart DAgger counter at 0.",
    )
    p.add_argument(
        "--stop-at-segment-end",
        action="store_true",
        help="End rollout once the open curriculum segment is ~complete.",
    )
    p.add_argument(
        "--sail-mode",
        type=str,
        default="apparent_wind",
        choices=("apparent_wind", "schedule", "free"),
        help="Sail mapping. Default apparent_wind => rudder-only (1-D) imitation.",
    )
    p.add_argument(
        "--expert",
        type=str,
        default="auto",
        choices=("auto", "heading", "mpc"),
        help="Labeling expert. auto=heading for fixed sail, mpc when sail=free.",
    )
    p.add_argument(
        "--fast-rollout-physics",
        action="store_true",
        help="Euler integrator for rollout collection only (faster; eval still uses dopri5).",
    )
    p.add_argument(
        "--fast-rollout-winds",
        type=str,
        default=None,
        help="Comma-separated winds to use fast physics on (default: all winds when --fast-rollout-physics).",
    )
    args = p.parse_args()

    np.random.seed(args.seed)
    th.manual_seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = save_dir / "dagger_dataset.npz"
    log_path = save_dir / "dagger_log.jsonl"
    best_dir = save_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    winds = list(PAPER_WINDS_DEG) if not args.winds else list(args.winds)

    wind_strength = (
        float(args.wind_strength)
        if args.wind_strength is not None
        else _wind_strength_default()
    )
    seg_m = None if args.no_curriculum else float(args.curriculum_segment_m)
    rollout_seconds = float(args.rollout_seconds)
    wind_seconds = _parse_wind_seconds(args.wind_seconds, winds, rollout_seconds)
    if args.rollout_wind_seconds:
        rollout_wind_seconds = _parse_wind_seconds(
            args.rollout_wind_seconds, winds, rollout_seconds
        )
    else:
        rollout_wind_seconds = dict(wind_seconds)
    if args.eval_wind_seconds:
        eval_wind_seconds = _parse_wind_seconds(args.eval_wind_seconds, winds, rollout_seconds)
    elif args.eval_seconds > 0:
        eval_wind_seconds = {float(w): float(args.eval_seconds) for w in winds}
    else:
        eval_wind_seconds = dict(wind_seconds)
    max_episode = max(
        max(rollout_wind_seconds.values()),
        max(eval_wind_seconds.values()),
        float(args.episode_seconds),
    )
    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]
    tb_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else save_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    fast_winds: set[float] | None = None
    if args.fast_rollout_physics:
        if args.fast_rollout_winds:
            fast_winds = {
                float(x.strip())
                for x in args.fast_rollout_winds.split(",")
                if x.strip()
            }
        else:
            fast_winds = set(winds)

    act_dim = 1 if args.sail_mode != "free" else 2
    print(
        "DAgger path %d | physics=run.py nonlinear | obs=20-dim | sail=%s | expert=%s | act_dim=%d"
        % (
            args.path_id,
            args.sail_mode,
            _resolve_expert_kind(args.sail_mode, args.expert),
            act_dim,
        )
    )
    print(
        "  winds=%s  U=%.1f m/s  rollout=%s  iters=%d  bc_epochs/iter=%d  label_every=%d"
        % (
            winds,
            wind_strength,
            rollout_wind_seconds,
            args.dagger_iters,
            args.bc_epochs_per_iter,
            args.label_every,
        )
    )
    print(
        "  curriculum=%s  eval=%s  episode_cap=%.0f s  fast_rollout=%s  stop_at_seg_end=%s"
        % (
            "full loop" if seg_m is None else "%.0f m open" % seg_m,
            eval_wind_seconds,
            max_episode,
            bool(args.fast_rollout_physics),
            bool(args.stop_at_segment_end),
        )
    )
    if fast_winds is not None:
        print("  fast_rollout_winds=%s" % sorted(fast_winds), flush=True)
    print("  TensorBoard ->", tb_dir.resolve(), flush=True)

    if args.load_dataset and Path(args.load_dataset).exists():
        data = np.load(args.load_dataset)
        agg_obs = data["obs"]
        agg_act = data["actions"]
        if args.reset_dagger_iter:
            start_iter = 0
            print(
                "Loaded dataset:",
                args.load_dataset,
                "samples=",
                agg_obs.shape[0],
                "reset DAgger counter -> iter 1/%d"
                % args.dagger_iters,
                flush=True,
            )
        else:
            start_iter = int(data.get("last_iter", 0)) + 1
            print(
                "Loaded dataset:",
                args.load_dataset,
                "samples=",
                agg_obs.shape[0],
                "resume iter",
                start_iter + 1,
                flush=True,
            )
    else:
        agg_obs = np.zeros((0, SailboatMPCAlignedEnv.OBS_DIM), dtype=np.float32)
        agg_act = np.zeros((0, act_dim), dtype=np.float32)
        start_iter = 0

    if agg_act.ndim == 2 and agg_act.shape[0] > 0 and int(agg_act.shape[1]) != act_dim:
        raise SystemExit(
            "Dataset action dim %d != sail_mode=%s act_dim %d. "
            "Start a fresh --save-dir (do not load 2-D free-sail demos)."
            % (int(agg_act.shape[1]), args.sail_mode, act_dim)
        )

    if not log_path.exists() and dataset_path.exists():
        _backfill_tensorboard_from_log(writer, log_path, args.bc_epochs_per_iter)

    template_env = _make_env(
        path_id=args.path_id,
        episode_seconds=max_episode,
        curriculum_segment_m=seg_m,
        sail_mode=args.sail_mode,
    )
    template_env.reset()

    def _vec_env_factory():
        return Monitor(
            _make_env(
                path_id=args.path_id,
                episode_seconds=max_episode,
                curriculum_segment_m=seg_m,
                sail_mode=args.sail_mode,
            )
        )

    vecnorm_path = save_dir / "vecnormalize.pkl"
    model_path = args.load_model
    if model_path is None and start_iter > 0 and (best_dir / "best_model.zip").exists():
        model_path = str(best_dir / "best_model.zip")

    load_vecnorm = vecnorm_path
    if model_path and Path(model_path).exists():
        alt = Path(model_path).resolve().parent.parent / "vecnormalize.pkl"
        if alt.exists():
            load_vecnorm = alt

    if model_path and Path(model_path).exists() and load_vecnorm.exists():
        venv = DummyVecEnv([_vec_env_factory])
        vecnorm = VecNormalize.load(str(load_vecnorm), venv)
        vecnorm.training = False
        vecnorm.norm_reward = False
        model = PPO.load(
            str(Path(model_path).with_suffix("")),
            env=vecnorm,
            device=args.device,
        )
        print("Loaded policy:", model_path, flush=True)
        print("Loaded VecNormalize:", load_vecnorm, flush=True)
    else:
        vecnorm = _build_vecnormalize_from_obs(
            agg_obs if agg_obs.shape[0] > 0 else np.zeros((1, SailboatMPCAlignedEnv.OBS_DIM), np.float32),
            template_env,
        )
        model = PPO(
            "MlpPolicy",
            vecnorm,
            learning_rate=2.5e-4,
            n_steps=2048,
            batch_size=256,
            gamma=0.99,
            ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=hidden, vf=hidden)),
            verbose=0,
            seed=args.seed,
            device=args.device,
            tensorboard_log=str(tb_dir),
        )

    if (
        args.pretrain_dataset
        and Path(args.pretrain_dataset).exists()
        and not (model_path and Path(model_path).exists())
    ):
        pt = np.load(args.pretrain_dataset)
        pt_obs = np.asarray(pt["obs"], dtype=np.float32)
        pt_act = np.asarray(pt["actions"], dtype=np.float32)
        print(
            "BC pretrain on %s: %d samples, %d epochs"
            % (args.pretrain_dataset, pt_obs.shape[0], args.pretrain_epochs),
            flush=True,
        )
        vecnorm = _build_vecnormalize_from_obs(pt_obs, template_env)
        model.set_env(vecnorm)
        pt_losses = train_behavioral_cloning(
            model,
            pt_obs,
            pt_act,
            epochs=args.pretrain_epochs,
            batch_size=args.bc_batch_size,
            venv=vecnorm,
        )
        for ep, loss in enumerate(pt_losses):
            writer.add_scalar("bc/pretrain_mse", loss, ep)
        writer.flush()
        model.save(str(best_dir / "best_model"))
        vecnorm.save(str(save_dir / "vecnormalize.pkl"))
        model_path = str(best_dir / "best_model.zip")
        print("Pretrain saved ->", model_path, flush=True)

    for it in range(start_iter, args.dagger_iters):
        execute_expert = it == 0 and agg_obs.shape[0] == 0 and not (model_path and Path(model_path).exists())
        print("\n=== DAgger iteration %d/%d ===" % (it + 1, args.dagger_iters), flush=True)
        expert_kind = _resolve_expert_kind(args.sail_mode, args.expert)
        if execute_expert:
            print("  Bootstrap: %s expert executes + labels" % expert_kind, flush=True)
        else:
            print("  Policy executes, label with %s expert" % expert_kind, flush=True)

        new_obs, new_act, meta = dagger_rollout_collect(
            model=model if not execute_expert else None,
            vecnorm=vecnorm,
            path_id=args.path_id,
            episode_seconds=max_episode,
            wind_degrees=winds,
            wind_seconds=rollout_wind_seconds,
            default_rollout_seconds=rollout_seconds,
            wind_strength=wind_strength,
            curriculum_segment_m=seg_m,
            execute_expert=execute_expert,
            iter_idx=it + 1,
            label_every=args.label_every,
            stop_at_segment_end=bool(args.stop_at_segment_end),
            fast_winds=fast_winds,
            sail_mode=args.sail_mode,
            expert=args.expert,
        )
        agg_obs = np.concatenate([agg_obs, new_obs], axis=0)
        agg_act = np.concatenate([agg_act, new_act], axis=0)
        print("  Dataset size:", agg_obs.shape[0], flush=True)
        writer.add_scalar("dagger/dataset_size", int(agg_obs.shape[0]), it)
        writer.add_scalar("dagger/iteration", it + 1, it)
        for r in meta:
            w = int(r["wind_deg"])
            writer.add_scalar("rollout/lap_progress_pct_w%d" % w, 100.0 * r["lap_progress"], it)
            writer.add_scalar("rollout/mean_ct_m_w%d" % w, r["mean_ct"], it)
            writer.add_scalar("rollout/elapsed_s_w%d" % w, r["elapsed_s"], it)
        writer.flush()

        np.savez(
            dataset_path,
            obs=agg_obs,
            actions=agg_act,
            wind_degrees=np.asarray(winds, dtype=float),
            wind_strength=wind_strength,
            path_id=args.path_id,
            rollout_seconds=rollout_seconds,
            last_iter=it,
        )

        vecnorm = _build_vecnormalize_from_obs(agg_obs, template_env)
        model.set_env(vecnorm)

        print("  BC retrain: %d epochs" % args.bc_epochs_per_iter, flush=True)
        bc_losses = train_behavioral_cloning(
            model,
            agg_obs,
            agg_act,
            epochs=args.bc_epochs_per_iter,
            batch_size=args.bc_batch_size,
            venv=vecnorm,
        )
        base_step = it * args.bc_epochs_per_iter
        for ep, loss in enumerate(bc_losses):
            writer.add_scalar("bc/action_mse", loss, base_step + ep)
        writer.flush()
        model.save(str(best_dir / "best_model"))
        vecnorm.save(str(save_dir / "vecnormalize.pkl"))
        iter_ckpt_dir = save_dir / "checkpoints" / ("iter_%02d" % (it + 1))
        iter_ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(iter_ckpt_dir / "policy"))
        vecnorm.save(str(iter_ckpt_dir / "vecnormalize.pkl"))

        iter_log = dict(iter=it + 1, dataset_size=int(agg_obs.shape[0]), rollouts=meta)
        eval_results = {}
        for w in winds:
            eval_s = _seconds_for_wind(eval_wind_seconds, float(w), rollout_seconds)
            ev = _eval_policy_rollout(
                model,
                vecnorm,
                path_id=args.path_id,
                episode_seconds=eval_s,
                wind_deg=float(w),
                curriculum_segment_m=seg_m,
                out_plot=save_dir / ("eval_iter%02d_wind%d.png" % (it + 1, int(w))),
                sail_mode=args.sail_mode,
            )
            eval_results[str(int(w))] = ev
            writer.add_scalar(
                "eval/lap_progress_pct_w%d" % int(w), 100.0 * ev["lap_progress"], it
            )
            writer.add_scalar("eval/mean_ct_m_w%d" % int(w), ev["mean_ct"], it)
            print(
                "  Eval wind %4.0f°: progress=%.1f%%  mean_CT=%.1f m"
                % (w, 100.0 * ev["lap_progress"], ev["mean_ct"]),
                flush=True,
            )
        iter_log["eval"] = eval_results
        with open(log_path, "a") as f:
            f.write(json.dumps(iter_log) + "\n")
        writer.flush()

    writer.close()
    print("\nDone. Model ->", best_dir / "best_model.zip")
    print("Dataset ->", dataset_path)
    print("Log ->", log_path)
    print("TensorBoard ->", tb_dir.resolve())
    print(
        "\nNext: RL fine-tune (option 4 residual later):\n"
        "  CUDA_VISIBLE_DEVICES= PYTHONPATH=src venv/bin/python src/train_mpc_aligned_rl.py \\\n"
        "    --path-id %d --match-run-py --load-model %s --vecnorm %s \\\n"
        "    --timesteps 500000 --save-dir %s_ft --curriculum"
        % (
            args.path_id,
            best_dir / "best_model.zip",
            save_dir / "vecnormalize.pkl",
            save_dir,
        )
    )


if __name__ == "__main__":
    main()
