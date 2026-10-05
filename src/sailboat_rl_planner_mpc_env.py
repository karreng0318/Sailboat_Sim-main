"""RL path planner + linear MPC tracker (hierarchical control).

High level (slow): policy outputs lateral offsets for a short local waypoint
polyline along the global path.
Low level (fast): ``LinearMPCFromYAML`` tracks that polyline every sim step.

Default plant matches table MPC: ``run_py_fidelity`` + schedule sail.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from path_guidance import point_at_arc_length_geom, tangent_heading_at_arc_length_geom
from sailboat_gym_env import SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS

_RUNPY_CFG = run_py_path1_mpc().cfg


def build_offset_waypoints(
    geom,
    s0: float,
    lat_norm: np.ndarray,
    *,
    ds: float,
    max_lat_m: float,
) -> np.ndarray:
    """Local open polyline: current projection + N laterally offset lookahead points."""
    a = np.clip(np.asarray(lat_norm, dtype=float).reshape(-1), -1.0, 1.0)
    n = int(a.size)
    pts = np.zeros((n + 1, 2), dtype=float)
    px0, py0, _ = point_at_arc_length_geom(geom, float(s0))
    pts[0, 0], pts[0, 1] = px0, py0
    for i, ai in enumerate(a):
        s = float(s0) + float(ds) * float(i + 1)
        perim = max(float(getattr(geom, "perim", 0.0)), 1e-6)
        if getattr(geom, "closed", False):
            s = float(s % perim)
        px, py, _ = point_at_arc_length_geom(geom, s)
        th = tangent_heading_at_arc_length_geom(geom, s)
        # Left-hand normal to path tangent.
        nx, ny = -math.sin(th), math.cos(th)
        lat = float(ai) * float(max_lat_m)
        pts[i + 1, 0] = px + lat * nx
        pts[i + 1, 1] = py + lat * ny
    return pts


class SailboatRLPlannerMPCEnv(SailboatGymEnv):
    """RL proposes local path offsets; MPC executes rudder (sail via schedule/AW)."""

    def __init__(
        self,
        *,
        plan_period: float = 5.0,
        n_waypoints: int = 4,
        waypoint_spacing_m: float = 20.0,
        max_lat_offset_m: float = 40.0,
        mpc_interval: int = 1,
        mpc_horizon: int = 50,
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
        self.plan_period = float(plan_period)
        self.n_waypoints = max(2, int(n_waypoints))
        self.waypoint_spacing_m = float(waypoint_spacing_m)
        self.max_lat_offset_m = float(max_lat_offset_m)
        self.mpc_interval = max(1, int(mpc_interval if not self.run_py_fidelity else 1))
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_waypoints,), dtype=np.float32
        )
        # base 16 + n plan offsets + |plan| mean
        self._obs_dim = 16 + self.n_waypoints + 1
        self.observation_space = spaces.Box(
            low=-np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            high=np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

        self._mpc = LinearMPCFromYAML(
            LinearMPCConfig(
                horizon=int(mpc_horizon),
                dt=self.sample_time,
                reference_mode="waypoint",
                **{k: float(RUNPY_DEFAULT_WEIGHTS[k]) for k in RUNPY_DEFAULT_WEIGHTS},
                Q_act=float(_RUNPY_CFG.Q_act),
                W_no_go_zone=float(_RUNPY_CFG.W_no_go_zone),
            )
        )
        self._cmd_smooth_alpha = RUNPY_CMD_SMOOTH_ALPHA if self.run_py_fidelity else 0.0
        self._planned_traj: Optional[np.ndarray] = None
        self._plan_norm = np.zeros(self.n_waypoints, dtype=np.float32)
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._plan_s0 = 0.0

    def _update_plan(self, action: np.ndarray, state: np.ndarray) -> None:
        assert self._path_geom is not None
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if a.size < self.n_waypoints:
            a = np.pad(a, (0, self.n_waypoints - a.size))
        a = a[: self.n_waypoints]
        self._plan_norm = a.astype(np.float32)
        # Anchor plan at current along-path progress (monotonic on open paths).
        s0 = float(self._path_s_progress)
        self._plan_s0 = s0
        self._planned_traj = build_offset_waypoints(
            self._path_geom,
            s0,
            a,
            ds=self.waypoint_spacing_m,
            max_lat_m=self.max_lat_offset_m,
        )

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._planned_traj is None or self._planned_traj.shape[0] < 2:
            return self._hold_rudder, self._hold_sail
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        # Track the RL-planned open polyline (not the global path).
        rud, sail, ok, _ = self._mpc.solve(
            self._planned_traj,
            1,
            sim_module.environment,
            float(self._integrator.t),
            use_warm_start=True,
            current_state=state,
            path_closed=False,
            speed_hint=max(0.5, speed),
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

    def _obs_with_plan(
        self, state: np.ndarray, err: dict, rudder_cmd: float, sail_cmd: float
    ) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder_cmd, sail_cmd)
        plan_mag = float(np.mean(np.abs(self._plan_norm)))
        return np.concatenate(
            [base, self._plan_norm.astype(np.float32), np.array([plan_mag], dtype=np.float32)]
        )

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        self._plan_norm[:] = 0.0
        # Zero-offset plan = follow global path locally.
        self._update_plan(self._plan_norm, self._integrator.y)
        err = self._guidance_errors(self._integrator.y)
        obs = self._obs_with_plan(self._integrator.y, err, 0.0, self._hold_sail)
        info["plan_lat_norm"] = self._plan_norm.copy()
        return obs, info

    def step(self, action):
        assert self._integrator is not None
        state0 = self._integrator.y
        self._update_plan(action, state0)
        self._decision_count += 1

        reward_sum = 0.0
        err = self._guidance_errors(state0)
        terminated = False
        truncated = False

        for sub in range(self._substeps):
            if not self.match_run_py:
                self._maybe_shift_wind()
            self._apply_gusts()
            state = self._integrator.y
            if sub % self.mpc_interval == 0:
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
            r = self._compute_reward(err, applied_rudder, applied_sail)
            # Mild penalty on large path deviations from the global reference plan.
            r -= 0.02 * float(np.mean(np.abs(self._plan_norm)))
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
        obs = self._obs_with_plan(
            self._integrator.y, err, self._applied_rudder, self._applied_sail
        )
        tw = sim_module.environment[sim_module.TRUE_WIND]
        perim = max(self._path_geom.perim, 1e-6)
        info = {
            "cross_track": err["cross_track"],
            "heading_err": err["heading_err"],
            "speed": err["speed"],
            "ds_forward": err["ds_forward"],
            "s_progress": err["s_progress"],
            "lap_progress": float(err["s_progress"] / perim),
            "episode_return": self._episode_return,
            "plan_lat_norm": self._plan_norm.copy(),
            "plan_s0": float(self._plan_s0),
            "wind_direction_deg": float(math.degrees(tw.direction)),
        }
        return obs, float(reward_sum), terminated, truncated, info
