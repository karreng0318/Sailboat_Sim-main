#!/usr/bin/env python3
"""
Behavioral cloning from ``run.py``-style MPC on path 1.

1. Roll out ``LinearMPCFromYAML`` (waypoint ref, ``mpc_solve_args``) on the nonlinear plant.
2. Record RL observations + actions in ``[-1, 1]`` Box format.
3. Supervised pretrain a PPO policy (MSE on actions).
4. Save ``best_model.zip`` + ``vecnormalize.pkl`` for ``train_rl.py --load-model``.

Example:
  # Collect demos + BC pretrain (run.py-matched physics)
  PYTHONPATH=src venv/bin/python src/train_bc_from_mpc.py \\
    --path-id 1 --match-run-py \\
    --wind -45 --wind -135 \\
    --save-dir rl_models_path1_bc

  # Fine-tune with RL (same physics)
  PYTHONPATH=src venv/bin/python src/train_rl.py \\
    --algo ppo --path-id 1 --match-run-py \\
    --load-model rl_models_path1_bc/best/best_model.zip \\
    --vecnorm rl_models_path1_bc/vecnormalize.pkl \\
    --timesteps 500000 --save-dir rl_models_path1_bc_ft \\
    --no-tacking-guidance --curriculum --net-arch 256,256,256,256,256,256
"""

from __future__ import annotations

import argparse
import math
from collections import namedtuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sail_control import apply_commands_to_sim, commands_to_policy_action
from run_py_physics import (
    DEFAULT_EPISODE_SECONDS,
    DEFAULT_TRAJ_POINTS,
    MAX_CONTROL_TRAJ_POINTS,
)
from mpc_rl_alignment import mpc_solve_args, run_py_path1_mpc
from path_guidance import (
    downsample_trajectory,
    infer_polyline_closed,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
)
from sailboat_gym_env import SailboatGymEnv
from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv
import simulation as sim_module
from simulation import POS_X, POS_Y, TRUE_WIND, VEL_X, VEL_Y, param_dict


DEFAULT_WINDS_12 = [float(30 * i) for i in range(12)]


def _resolve_winds(winds: list[float] | None, wind_sweep: str | None) -> list[float]:
    """Parse wind list; prefer repeatable ``--wind`` (safe for negative degrees)."""
    if winds:
        return list(winds)
    if wind_sweep:
        return [float(x.strip()) for x in wind_sweep.split(",") if x.strip()]
    return list(DEFAULT_WINDS_12)


def _wind_strength_default() -> float:
    return float(param_dict["simulator"]["initial"].get("wind_strength", 10.0))


def _set_wind(wind_deg: float, strength: float) -> None:
    wd = math.radians(wind_deg)
    TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
    tw = TrueWind(
        strength * math.cos(wd),
        strength * math.sin(wd),
        float(strength),
        float(wd),
    )
    sim_module.environment[TRUE_WIND] = tw


def _commands_to_action(
    rudder: float,
    sail: float,
    *,
    max_rudder: float,
    max_sail: float,
    min_sail: float,
    sail_mode: str = "free",
) -> np.ndarray:
    return commands_to_policy_action(
        rudder,
        sail,
        max_rudder=max_rudder,
        max_sail=max_sail,
        min_sail=min_sail,
        sail_mode=sail_mode,
    )


def _parse_wind_seconds(spec: str | None, winds: list[float], default: float) -> dict[float, float]:
    out = {float(w): float(default) for w in winds}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part or ":" not in part:
            raise ValueError("Expected WIND:SEC pairs, got %r" % part)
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
    path_id: int,
    episode_seconds: float,
    traj_n: int,
    *,
    match_run_py: bool,
    mpc_aligned: bool,
) -> SailboatGymEnv:
    kw = dict(
        path_id=path_id,
        episode_seconds=episode_seconds,
        randomize_wind=False,
        tacking_guidance=False,
        tiered_reward=False,
        reward_mode="track",
        reference_progress_mode="instant",
        terminate_on_off_track=False,
        terminate_on_stall=False,
        match_run_py=match_run_py,
        sail_mode="apparent_wind" if match_run_py else "free",
    )
    if match_run_py:
        kw["traj_points"] = DEFAULT_TRAJ_POINTS
        kw["max_traj_points"] = MAX_CONTROL_TRAJ_POINTS
    else:
        kw["traj_points"] = 2000
        kw["max_traj_points"] = traj_n
    if mpc_aligned:
        return SailboatMPCAlignedEnv(**kw)
    return SailboatGymEnv(**kw)


def collect_mpc_demonstrations(
    *,
    path_id: int,
    episode_seconds: float,
    wind_degrees: list[float],
    wind_seconds: dict[float, float] | None,
    wind_strength: float,
    traj_n: int = 800,
    match_run_py: bool = False,
    mpc_aligned: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """MPC rollouts; returns (obs, actions, per-wind metadata)."""
    if wind_seconds is None:
        wind_seconds = {float(w): float(episode_seconds) for w in wind_degrees}
    env0 = _make_env(
        path_id, episode_seconds, traj_n, match_run_py=match_run_py, mpc_aligned=mpc_aligned
    )
    env0.reset()
    traj = np.asarray(env0._traj_xy, dtype=float)
    closed = infer_polyline_closed(traj)
    geom = prepare_polyline_geometry(traj, closed)

    mpc = run_py_path1_mpc()
    cfg = mpc.cfg

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    meta: list[dict] = []

    for wind_deg in wind_degrees:
        ep_s = _seconds_for_wind(wind_seconds, float(wind_deg), episode_seconds)
        env = _make_env(
            path_id, ep_s, traj_n, match_run_py=match_run_py, mpc_aligned=mpc_aligned
        )
        env._traj_xy = traj
        env._path_geom = geom
        env._path_closed = closed
        env.reset()
        # Episode nominal wind (gusts add on top via _apply_gusts).
        _set_wind(wind_deg, wind_strength)
        TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
        wd = math.radians(wind_deg)
        env._base_wind = TrueWind(
            wind_strength * math.cos(wd),
            wind_strength * math.sin(wd),
            float(wind_strength),
            float(wd),
        )

        prev_rudder = 0.0
        prev_sail = float(env._prev_sail)
        steps = int(ep_s / env.sample_time)
        xs, ys = [], []
        max_s_progress = 0.0

        ct_series = []
        for step_i in range(steps):
            if step_i > 0 and step_i % 500 == 0:
                print(
                    "    wind=%5.1f°  step %d/%d (%.0f%%)"
                    % (wind_deg, step_i, steps, 100.0 * step_i / steps),
                    flush=True,
                )
            env._apply_gusts()
            st = env._integrator.y
            px, py = float(st[POS_X]), float(st[POS_Y])
            spd = math.hypot(float(st[VEL_X]), float(st[VEL_Y]))
            err = env._guidance_errors(st, advance_checkpoint=True)
            ct_series.append(float(err["cross_track"]))
            max_s_progress = max(max_s_progress, float(err["s_progress"]))
            obs = env._obs_from_err(st, err, prev_rudder, prev_sail)

            nwp, solve_kw, traj_mpc, _ = mpc_solve_args(
                cfg, geom, traj, px, py, spd, path_closed=closed, s_progress=float(err["s_progress"])
            )
            rud, sail, ok, _ = mpc.solve(
                traj_mpc,
                nwp,
                sim_module.environment,
                env._integrator.t,
                use_warm_start=True,
                current_state=st,
                **solve_kw,
            )
            if not ok:
                rud, sail = prev_rudder, prev_sail

            action = _commands_to_action(
                rud,
                sail,
                max_rudder=env.max_rudder,
                max_sail=env.max_sail,
                min_sail=env.min_sail,
                sail_mode=env.sail_mode,
            )
            all_obs.append(obs)
            all_act.append(action)
            xs.append(px)
            ys.append(py)

            prev_rudder, prev_sail = apply_commands_to_sim(env, st, rud, sail)
            env._integrator.integrate(env._integrator.t + env.sample_time)

        lap = float(max_s_progress / max(geom.perim, 1e-6))
        meta.append(
            dict(
                wind_deg=float(wind_deg),
                episode_seconds=float(ep_s),
                n_steps=steps,
                lap_progress=lap,
                mean_ct=float(np.mean(ct_series)),
                mpc_aligned=mpc_aligned,
            )
        )
        print(
            "  wind=%5.1f°  t=%.0fs  steps=%d  path progress=%.1f%%  mean_CT=%.1f m"
            % (wind_deg, ep_s, steps, 100.0 * lap, meta[-1]["mean_ct"]),
            flush=True,
        )

    obs_arr = np.asarray(all_obs, dtype=np.float32)
    act_arr = np.asarray(all_act, dtype=np.float32)
    return obs_arr, act_arr, meta


def _build_vecnormalize_from_obs(
    obs: np.ndarray, env: SailboatGymEnv
) -> VecNormalize:
    """Fit observation normalization stats on demonstration data."""
    def _mk():
        return Monitor(env)

    venv = DummyVecEnv([_mk])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, training=True)
    # Update running stats with all demo observations (batched for speed).
    batch = 4096
    for i in range(0, obs.shape[0], batch):
        chunk = obs[i : i + batch]
        for row in chunk:
            venv.normalize_obs(row)
    venv.training = False
    return venv


def train_behavioral_cloning(
    model: PPO,
    obs: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    venv: VecNormalize,
) -> list[float]:
    """Supervised MSE on policy mean actions (normalized observations)."""
    n = obs.shape[0]
    losses: list[float] = []
    device = model.device
    policy = model.policy
    policy.train()

    for epoch in range(epochs):
        perm = np.random.permutation(n)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            obs_batch = obs[idx]
            act_batch = actions[idx]
            obs_norm = np.asarray([venv.normalize_obs(o) for o in obs_batch], dtype=np.float32)

            obs_t = th.as_tensor(obs_norm, device=device)
            act_t = th.as_tensor(act_batch, device=device)

            distribution = policy.get_distribution(obs_t)
            pred = distribution.distribution.mean
            loss = F.mse_loss(pred, act_t)

            policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            policy.optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            print("  BC epoch %3d/%d  action MSE=%.5f" % (epoch + 1, epochs, mean_loss))

    policy.eval()
    return losses


def _eval_bc_rollout(
    model: PPO,
    venv: VecNormalize,
    *,
    path_id: int,
    episode_seconds: float,
    wind_deg: float,
    traj_n: int,
    match_run_py: bool,
    mpc_aligned: bool,
    out_plot: Path | None,
) -> dict:
    env_probe = _make_env(
        path_id, episode_seconds, traj_n, match_run_py=match_run_py, mpc_aligned=mpc_aligned
    )
    env_probe.reset()
    traj = np.asarray(env_probe._traj_xy, dtype=float)
    closed = infer_polyline_closed(traj)
    geom = prepare_polyline_geometry(traj, closed)

    def _mk():
        e = _make_env(
            path_id, episode_seconds, traj_n, match_run_py=match_run_py, mpc_aligned=mpc_aligned
        )
        e._traj_xy = traj
        e._path_geom = geom
        e._path_closed = closed
        return Monitor(e)

    eval_venv = DummyVecEnv([_mk])
    eval_venv = VecNormalize(
        eval_venv, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False
    )
    eval_venv.obs_rms = venv.obs_rms
    eval_venv.training = False
    eval_venv.norm_reward = False

    model.set_env(eval_venv)
    base = eval_venv.venv.envs[0].env
    base.reset()
    _set_wind(wind_deg, _wind_strength_default())
    wd = math.radians(wind_deg)
    ws = _wind_strength_default()
    TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
    base._base_wind = TrueWind(
        ws * math.cos(wd), ws * math.sin(wd), float(ws), float(wd)
    )

    obs = eval_venv.reset()
    xs, ys, cts = [], [], []
    max_s_progress = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = eval_venv.step(action)
        st = base._integrator.y
        xs.append(float(st[0]))
        ys.append(float(st[1]))
        cts.append(float(infos[0].get("cross_track", np.nan)))
        max_s_progress = max(max_s_progress, float(infos[0].get("s_progress", 0.0)))
        done = bool(dones[0])

    lap = float(max_s_progress / max(geom.perim, 1e-6))
    result = dict(lap_progress=lap, mean_ct=float(np.nanmean(cts)))

    if out_plot is not None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.5, lw=1, label="reference")
        ax.plot(xs, ys, "b-", lw=1.2, label="BC policy")
        ax.scatter(xs[0], ys[0], c="g", s=30)
        ax.scatter(xs[-1], ys[-1], c="r", s=30)
        ax.set_aspect("equal")
        ax.set_title(
            "BC eval wind %.0f°  progress %.0f%%  mean CT %.1f m"
            % (wind_deg, 100.0 * lap, result["mean_ct"])
        )
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_plot, dpi=130)
        plt.close(fig)

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="BC pretrain from MPC demonstrations")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--episode-seconds", type=float, default=DEFAULT_EPISODE_SECONDS)
    p.add_argument("--traj-points", type=int, default=MAX_CONTROL_TRAJ_POINTS)
    p.add_argument(
        "--match-run-py",
        action="store_true",
        default=True,
        help="Use run.py physics (JONSWAP, gusts, current, dopri5, 10k/5k traj). Default: on.",
    )
    p.add_argument(
        "--no-match-run-py",
        dest="match_run_py",
        action="store_false",
        help="Legacy light env (no JONSWAP/gusts, 800-point path).",
    )
    p.add_argument(
        "--wind",
        dest="winds",
        action="append",
        type=float,
        metavar="DEG",
        help="Wind direction for demos (repeatable). Use this for negatives: --wind -45 --wind -135",
    )
    p.add_argument(
        "--wind-sweep",
        type=str,
        default=None,
        metavar="D1,D2,...",
        help="Comma-separated wind directions. For negatives use '=' form: --wind-sweep=-45,-135",
    )
    p.add_argument(
        "--wind-seconds",
        type=str,
        default=None,
        metavar="DEG:SEC,...",
        help="Per-wind demo duration, e.g. -45:720,-135:1400",
    )
    p.add_argument(
        "--mpc-aligned",
        action="store_true",
        default=True,
        help="20-dim MPC-aligned observations (default: on).",
    )
    p.add_argument("--no-mpc-aligned", dest="mpc_aligned", action="store_false")
    p.add_argument("--wind-strength", type=float, default=None)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_bc")
    p.add_argument("--demos", type=str, default=None, help="Load existing .npz instead of collecting")
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--bc-epochs", type=int, default=40)
    p.add_argument("--bc-batch-size", type=int, default=512)
    p.add_argument("--net-arch", type=str, default="256,256,256,256,256,256")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--eval-wind",
        type=float,
        default=-45.0,
        help="Wind for BC eval plot. For negatives on CLI use: --eval-wind=-45",
    )
    args = p.parse_args()

    np.random.seed(args.seed)
    th.manual_seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    demos_path = Path(args.demos) if args.demos else save_dir / "mpc_demos.npz"
    wind_strength = (
        float(args.wind_strength)
        if args.wind_strength is not None
        else _wind_strength_default()
    )
    winds = _resolve_winds(args.winds, args.wind_sweep)
    if not args.winds and not args.wind_sweep:
        winds = [-45.0, -135.0]
    wind_seconds = _parse_wind_seconds(args.wind_seconds, winds, float(args.episode_seconds))

    if args.demos or demos_path.exists():
        if not demos_path.exists():
            raise FileNotFoundError(demos_path)
        print("Loading demonstrations:", demos_path)
        data = np.load(demos_path)
        obs = data["obs"]
        actions = data["actions"]
        if "mpc_aligned" in data:
            args.mpc_aligned = bool(data["mpc_aligned"])
    else:
        print(
            "Collecting MPC demos: path %d, winds=%s durations=%s, U=%.1f m/s, run.py=%s, mpc_aligned=%s"
            % (
                args.path_id,
                winds,
                wind_seconds,
                wind_strength,
                args.match_run_py,
                args.mpc_aligned,
            ),
            flush=True,
        )
        obs, actions, meta = collect_mpc_demonstrations(
            path_id=args.path_id,
            episode_seconds=args.episode_seconds,
            wind_degrees=winds,
            wind_seconds=wind_seconds,
            wind_strength=wind_strength,
            traj_n=args.traj_points,
            match_run_py=args.match_run_py,
            mpc_aligned=args.mpc_aligned,
        )
        np.savez(
            demos_path,
            obs=obs,
            actions=actions,
            wind_degrees=np.asarray(winds, dtype=float),
            wind_strength=wind_strength,
            path_id=args.path_id,
            episode_seconds=args.episode_seconds,
            mpc_aligned=bool(args.mpc_aligned),
        )
        (save_dir / "collect_meta.json").write_text(
            __import__("json").dumps(meta, indent=2) + "\n"
        )
        print("Saved %d transitions -> %s" % (obs.shape[0], demos_path.resolve()))
        if args.collect_only:
            return

    print("Dataset: %d samples, obs_dim=%d" % (obs.shape[0], obs.shape[1]))

    template_env = _make_env(
        args.path_id,
        args.episode_seconds,
        args.traj_points,
        match_run_py=args.match_run_py,
        mpc_aligned=args.mpc_aligned,
    )
    template_env.reset()
    venv = _build_vecnormalize_from_obs(obs, template_env)

    hidden = [int(x) for x in args.net_arch.split(",") if x.strip()]
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=hidden, vf=hidden)),
        verbose=0,
        seed=args.seed,
    )

    print("BC training: %d epochs, batch %d" % (args.bc_epochs, args.bc_batch_size))
    train_behavioral_cloning(
        model,
        obs,
        actions,
        epochs=args.bc_epochs,
        batch_size=args.bc_batch_size,
        venv=venv,
    )

    best_dir = save_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(best_dir / "best_model"))
    venv.save(str(save_dir / "vecnormalize.pkl"))
    model.save(str(save_dir / "ppo_bc_pretrained"))
    print("Saved BC policy ->", best_dir / "best_model.zip")
    print("Saved VecNormalize ->", save_dir / "vecnormalize.pkl")

    print("Quick BC eval (wind=%.0f°) ..." % args.eval_wind)
    ev = _eval_bc_rollout(
        model,
        venv,
        path_id=args.path_id,
        episode_seconds=args.episode_seconds,
        wind_deg=args.eval_wind,
        traj_n=args.traj_points,
        match_run_py=args.match_run_py,
        mpc_aligned=args.mpc_aligned,
        out_plot=save_dir / "bc_eval.png",
    )
    print(
        "  progress=%.1f%%  mean cross-track=%.2f m  plot=%s"
        % (100.0 * ev["lap_progress"], ev["mean_ct"], save_dir / "bc_eval.png")
    )
    print(
        "\nFine-tune with RL:\n"
        "  PYTHONPATH=src venv/bin/python src/train_rl.py --algo ppo --path-id %d --match-run-py \\\n"
        "    --load-model %s --vecnorm %s \\\n"
        "    --timesteps 500000 --save-dir %s_ft --no-tacking-guidance --curriculum \\\n"
        "    --net-arch %s"
        % (
            args.path_id,
            best_dir / "best_model.zip",
            save_dir / "vecnormalize.pkl",
            save_dir,
            args.net_arch,
        )
    )


if __name__ == "__main__":
    main()
