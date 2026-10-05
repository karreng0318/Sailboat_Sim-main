"""Hierarchical classical stack: fixed global checkpoints → spline local → MPC.

Global: path checkpoints every ``spacing_m`` (clamped 10–50 m).
Local: Catmull-Rom spline connecting upcoming checkpoints → 10 state knots
       ``(x, y, yaw, v_surge, yaw_rate)``.
Tracker: ``LinearMPCFromYAML.solve_state_traj``.

Default ``xy_only_ref=True`` matches table / FOLLOW waypoint MPC behavior
(position tracking only). Set False to track full state refs.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from global_checkpoint_plan import global_checkpoints, nearest_checkpoint_index
from local_spline_planner import plan_local_state_traj
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from sailboat_gym_env import SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS

_RUNPY_CFG = run_py_path1_mpc().cfg


class SailboatSplineStateMPCEnv(SailboatGymEnv):
    """Fixed global plan + classical spline local plan + MPC tracker."""

    def __init__(
        self,
        *,
        spacing_m: float = 25.0,
        n_local_points: int = 5,
        lookahead_m: float = 100.0,
        waypoint_spacing_m: float = 20.0,
        plan_period: float = 5.0,
        mpc_horizon: int = 50,
        xy_only_ref: bool = True,
        baseline_like_local: bool = True,
        blend_boat: bool = False,
        run_py_fidelity: bool = True,
        use_predefined_sail: bool = True,
        **kwargs,
    ):
        if use_predefined_sail:
            kwargs.setdefault("sail_mode", "schedule")
        elif run_py_fidelity or kwargs.get("match_run_py", False):
            kwargs.setdefault("sail_mode", "apparent_wind")
        kwargs.setdefault("match_run_py", True)
        kwargs.setdefault("tacking_guidance", False)
        kwargs.setdefault("tiered_reward", False)
        kwargs.setdefault("reward_mode", "track")
        kwargs.setdefault("objective", "path")
        kwargs.setdefault("reference_progress_mode", "instant")
        super().__init__(**kwargs)

        self.run_py_fidelity = bool(run_py_fidelity)
        self.spacing_m = float(np.clip(float(spacing_m), 10.0, 50.0))
        self.n_local_points = max(2, int(n_local_points))
        self.lookahead_m = float(lookahead_m)
        self.waypoint_spacing_m = float(waypoint_spacing_m)
        self.plan_period = float(plan_period)
        self.xy_only_ref = bool(xy_only_ref)
        self.baseline_like_local = bool(baseline_like_local)
        self.blend_boat = bool(blend_boat)
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        # Dummy continuous action (classical stack; no RL yet).
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.ones(16, dtype=np.float32) * 5.0,
            high=np.ones(16, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

        # Match path-1 table MPC weights; arclength cost when tracking full state.
        ref_mode = "waypoint" if self.xy_only_ref else "arclength"
        self._mpc = LinearMPCFromYAML(
            LinearMPCConfig(
                horizon=int(mpc_horizon),
                dt=self.sample_time,
                reference_mode=ref_mode,
                **{k: float(RUNPY_DEFAULT_WEIGHTS[k]) for k in RUNPY_DEFAULT_WEIGHTS},
                Q_act=float(_RUNPY_CFG.Q_act),
                W_no_go_zone=float(_RUNPY_CFG.W_no_go_zone),
            )
        )
        self._cmd_smooth_alpha = RUNPY_CMD_SMOOTH_ALPHA if self.run_py_fidelity else 0.0
        self._checkpoints: Optional[np.ndarray] = None
        self._local_traj: Optional[np.ndarray] = None
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._cp_idx = 0

    def _ensure_global(self) -> None:
        assert self._path_geom is not None
        self._checkpoints = global_checkpoints(
            self._path_geom, spacing_m=self.spacing_m, include_start=True
        )

    def _replan(self, state: np.ndarray) -> None:
        assert self._checkpoints is not None and self._path_geom is not None
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        self._local_traj = plan_local_state_traj(
            self._path_geom,
            self._checkpoints,
            s_progress=float(self._path_s_progress),
            speed=max(0.5, speed),
            n_points=self.n_local_points,
            lookahead_m=self.lookahead_m,
            waypoint_spacing_m=self.waypoint_spacing_m,
            boat_xy=(float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])),
            blend_boat=self.blend_boat,
            baseline_like=self.baseline_like_local,
        )
        self._cp_idx = nearest_checkpoint_index(
            self._checkpoints, float(self._path_s_progress), ahead=True
        )

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._local_traj is None:
            return self._hold_rudder, self._hold_sail
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        if self.xy_only_ref:
            # Same interface as baseline FOLLOW / table waypoint MPC on a short polyline.
            rud, sail, ok, _ = self._mpc.solve(
                self._local_traj[:, :2],
                1,
                sim_module.environment,
                float(self._integrator.t),
                use_warm_start=True,
                current_state=state,
                path_closed=False,
                speed_hint=max(0.5, speed),
            )
        else:
            rud, sail, ok, _ = self._mpc.solve_state_traj(
                self._local_traj,
                sim_module.environment,
                current_state=state,
                xy_only=False,
            )
        if ok:
            return (
                float(np.clip(rud, -self.max_rudder, self.max_rudder)),
                float(np.clip(sail, self.min_sail, self.max_sail)),
            )
        return self._hold_rudder, self._hold_sail

    def _apply_actuator_commands(
        self, rudder_cmd: float, sail_cmd: float, state: np.ndarray
    ) -> tuple[float, float]:
        if self.sail_mode != "free":
            sail_cmd = self._resolve_sail_command(state, sail_cmd)
        if self._cmd_smooth_alpha > 0.0:
            alpha = self._cmd_smooth_alpha
            applied_rudder = alpha * self._applied_rudder + (1.0 - alpha) * float(rudder_cmd)
            applied_sail = alpha * self._applied_sail + (1.0 - alpha) * float(sail_cmd)
        else:
            applied_rudder = float(rudder_cmd)
            applied_sail = float(sail_cmd)
        applied_rudder = float(np.clip(applied_rudder, -self.max_rudder, self.max_rudder))
        applied_sail = float(np.clip(applied_sail, self.min_sail, self.max_sail))
        self._applied_rudder = applied_rudder
        self._applied_sail = applied_sail
        return applied_rudder, applied_sail

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._ensure_global()
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        st = self._integrator.y
        self._replan(st)
        err = self._guidance_errors(st)
        obs = self._obs_from_err(st, err, 0.0, self._hold_sail)
        info["n_checkpoints"] = int(len(self._checkpoints))
        info["checkpoint_idx"] = int(self._cp_idx)
        info["local_traj"] = None if self._local_traj is None else self._local_traj.copy()
        info["spacing_m"] = self.spacing_m
        return obs, info

    def step(self, action=None):
        assert self._integrator is not None
        self._replan(self._integrator.y)
        self._decision_count += 1

        reward_sum = 0.0
        err = self._guidance_errors(self._integrator.y)
        terminated = False
        truncated = False
        xs, ys = [], []

        for _sub in range(self._substeps):
            if not self.match_run_py:
                self._maybe_shift_wind()
            self._apply_gusts()
            state = self._integrator.y
            self._hold_rudder, self._hold_sail = self._mpc_commands(state)
            applied_rudder, applied_sail = self._apply_actuator_commands(
                self._hold_rudder, self._hold_sail, state
            )
            sim_module.environment[sim_module.RUDDER_ANGLE] = applied_rudder
            sim_module.environment[sim_module.SAIL_ANGLE] = applied_sail
            self._integrator.integrate(self._integrator.t + self.sample_time)
            self._sim_step_count += 1
            self._step_count += 1

            err = self._guidance_errors(self._integrator.y)
            st = self._integrator.y
            xs.append(float(st[sim_module.POS_X]))
            ys.append(float(st[sim_module.POS_Y]))
            r = self._compute_reward(err, applied_rudder, applied_sail)
            reward_sum += r
            self._episode_return += r
            self._prev_prev_rudder = self._prev_rudder
            self._prev_prev_sail = self._prev_sail
            self._prev_rudder = applied_rudder
            self._prev_sail = applied_sail
            self._prev_s_progress = err["s_progress"]

            if err["speed"] < 0.25:
                self._low_speed_steps += 1
            else:
                self._low_speed_steps = 0
            if self.terminate_on_off_track and err["cross_track"] > self.max_cross_track:
                terminated = True
            if self.terminate_on_stall and self._low_speed_steps > 800:
                terminated = True
            if self._sim_step_count >= int(self.episode_seconds / self.sample_time):
                truncated = True
            if terminated or truncated:
                break

        truncated = truncated or bool(self._decision_count >= self.max_steps)
        obs = self._obs_from_err(
            self._integrator.y, err, self._applied_rudder, self._applied_sail
        )
        perim = max(self._path_geom.perim, 1e-6)
        tw = sim_module.environment[sim_module.TRUE_WIND]
        info = {
            "cross_track": err["cross_track"],
            "heading_err": err["heading_err"],
            "speed": err["speed"],
            "ds_forward": err["ds_forward"],
            "s_progress": err["s_progress"],
            "lap_progress": float(err["s_progress"] / perim),
            "episode_return": self._episode_return,
            "n_checkpoints": int(len(self._checkpoints)),
            "checkpoint_idx": int(self._cp_idx),
            "local_traj": None if self._local_traj is None else self._local_traj.copy(),
            "spacing_m": self.spacing_m,
            "xs": xs,
            "ys": ys,
            "wind_direction_deg": float(math.degrees(tw.direction)),
        }
        return obs, float(reward_sum), terminated, truncated, info
