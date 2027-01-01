"""
Gymnasium environment for RL sailboat control (rudder + sail references).

Wraps the nonlinear ODE in ``simulation.py`` with polyline path-following rewards.
"""

from __future__ import annotations

import copy
import math
import os
from collections import namedtuple
from typing import Any, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from generate_global_traj import generate_global_trajectory
from path_guidance import (
    align_arc_to_forward_progress,
    arc_length_at_xy_forward,
    crossed_lap_start_vertex,
    downsample_trajectory,
    forward_path_buffer,
    infer_polyline_closed,
    lookahead_polyline_target,
    point_at_arc_length_geom,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
    tangent_heading_at_arc_length_geom,
    truncate_trajectory_to_arc_length,
    wrap_pi,
)
from sail_control import (
    SAIL_MODES,
    make_predefined_sail_schedule,
    sail_from_apparent_wind,
    sail_from_aw_lut,
    schedule_sail_at,
)
from simulation import (
    HULL_SPEED,
    OBSTACLES,
    POS_X,
    POS_Y,
    ROLL,
    RUDDER_ANGLE,
    RUDDER_STATE,
    SAIL_ANGLE,
    SAIL_STATE,
    TRUE_WIND,
    VEL_X,
    VEL_Y,
    WAVE,
    WATER_CURRENT,
    YAW,
    YAW_RATE,
    actor_dynamics,
    calculate_apparent_wind,
    param_dict,
    solve,
)

import simulation as sim_module

try:
    from scipy.integrate import ode as _scipy_ode
except ImportError:
    _scipy_ode = None

from run_py_physics import (
    DEFAULT_EPISODE_SECONDS,
    DEFAULT_TRAJ_POINTS,
    MAX_CONTROL_TRAJ_POINTS,
    apply_run_py_gusts,
    build_run_py_environment,
    create_gust_generator,
)


def _deq_sparse(time, state):
    diff = solve(time, state)
    diff[sim_module.VEL_Z] = 0
    diff[sim_module.PITCH_RATE] = 0
    diff[sim_module.ROLL_RATE] = 0
    return diff


def _deq_full(time, state):
    """Full 6-DOF dynamics: roll, pitch and heave are integrated, not frozen."""
    return solve(time, state)


def _plant_deq():
    """Paper plant (frozen roll/pitch/heave) unless SAILBOAT_ROLL_DOF=1."""
    import os
    return _deq_full if os.environ.get("SAILBOAT_ROLL_DOF", "0") == "1" else _deq_sparse


def _rk4_step(deq, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = np.asarray(deq(t, y), dtype=float)
    k2 = np.asarray(deq(t + 0.5 * dt, y + 0.5 * dt * k1), dtype=float)
    k3 = np.asarray(deq(t + 0.5 * dt, y + 0.5 * dt * k2), dtype=float)
    k4 = np.asarray(deq(t + dt, y + dt * k3), dtype=float)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class _DopriIntegrator:
    """``dopri5`` integrator — same as ``run.py`` ``init_integrator``.

    dopri5 can exhaust its step budget on a smooth, finite state and then
    leave time frozen. The episode keeps calling the controller and never
    finishes. When that happens, the rest of the interval is taken with RK4
    and dopri5 is restarted from the new state.
    """

    def __init__(self, deq, x0, t0: float = 0.0):
        if _scipy_ode is None:
            raise RuntimeError("scipy required for match_run_py (dopri5 integrator)")
        self.deq = deq
        # A doomed dopri5 call used to spend the full 50000-step budget, about
        # 10 s, and then leave time frozen. A smaller budget still covers a
        # normal 0.1 s step and lets the RK4 recovery start promptly.
        self.integrator = _scipy_ode(deq).set_integrator("dopri5", nsteps=4000)
        self.integrator.set_initial_value(np.asarray(x0, dtype=float), float(t0))
        self.rk4_recoveries = 0

    @property
    def t(self) -> float:
        return float(self.integrator.t)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self.integrator.y, dtype=float)

    def set_initial_value(self, x0, t0: float = 0.0):
        self.integrator.set_initial_value(np.asarray(x0, dtype=float), float(t0))

    def integrate(self, end_time: float):
        end_time = float(end_time)
        self.integrator.integrate(end_time)
        if self.integrator.successful() and float(self.integrator.t) >= end_time - 1e-9:
            return
        t = float(self.integrator.t)
        y = np.asarray(self.integrator.y, dtype=float).copy()
        if not np.isfinite(y).all():
            return
        self.rk4_recoveries += 1
        while t < end_time - 1e-12:
            dt = min(0.02, end_time - t)
            y_next = _rk4_step(self.deq, t, y, dt)
            if not np.isfinite(y_next).all():
                break
            y = y_next
            t += dt
        self.integrator.set_initial_value(y, t)


class _EulerIntegrator:
    def __init__(self, deq, max_dt: float = 0.01):
        self.deq = deq
        self.max_dt = max_dt
        self.t = 0.0
        self.y = None

    def set_initial_value(self, x0, t0: float = 0.0):
        self.y = np.asarray(x0, dtype=float).copy()
        self.t = float(t0)

    def integrate(self, end_time: float):
        while end_time - self.t > 1.1 * self.max_dt:
            self.integrate(self.t + self.max_dt)
        self.y = self.y + self.deq(self.t, self.y) * (end_time - self.t)
        self.t = float(end_time)


class SailboatGymEnv(gym.Env):
    """Continuous rudder + sail references on the global reference trajectory."""

    metadata = {"render_modes": []}

    # ``LinearMPCFromYAML`` defaults (``run_py_path1_mpc`` / path-1 MPC).
    MPC_RUDDER_LIMIT_RAD = math.pi / 3.0
    MPC_SAIL_LIMIT_RAD = math.pi
    MPC_MIN_SAIL_RAD = 0.0
    # Per-step actuator slew caps in ``simulation._deq`` (actor dynamics branch).
    MPC_RUDDER_SLEW_PER_STEP = math.pi / 30.0
    MPC_SAIL_SLEW_PER_STEP = math.pi / 10.0

    def __init__(
        self,
        *,
        path_id: int = 5,
        traj_points: int = 2000,
        max_traj_points: int = 800,
        episode_seconds: float = 90.0,
        sample_time: float = 0.1,
        sim_waves: bool = False,
        max_cross_track: float = 55.0,
        guidance_buffer_size: int = 100,
        use_forward_buffer: bool = True,
        tacking_guidance: bool = True,
        objective: str = "path",
        reward_mode: str = "track",
        tiered_reward: bool = True,
        reference_progress_mode: str = "monotonic",
        mark_radius: float = 25.0,
        n_marks: int = 8,
        randomize_wind: bool = False,
        wind_mode: str = "discrete",
        wind_directions_deg: Optional[Sequence[float]] = None,
        wind_dir_spread_deg: float = 90.0,
        wind_strength_jitter: float = 0.2,
        wind_shift_during_episode: bool = False,
        wind_shift_rate_deg_per_s: float = 0.0,
        curriculum_segment_m: Optional[float] = None,
        terminate_on_off_track: bool = True,
        terminate_on_stall: bool = True,
        match_run_py: bool = False,
        mpc_actuator_limits: Optional[bool] = None,
        enforce_slew_limits: Optional[bool] = None,
        fast_integrator: bool = False,
        sail_mode: str | None = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.match_run_py = bool(match_run_py)
        self.fast_integrator = bool(fast_integrator)
        if sail_mode is None:
            sail_mode = "apparent_wind" if self.match_run_py else "free"
        self.sail_mode = str(sail_mode).strip().lower()
        if self.sail_mode not in SAIL_MODES:
            raise ValueError("sail_mode must be one of %s, got %r" % (SAIL_MODES, sail_mode))
        if mpc_actuator_limits is None:
            mpc_actuator_limits = self.match_run_py
        self.mpc_actuator_limits = bool(mpc_actuator_limits)
        if enforce_slew_limits is None:
            enforce_slew_limits = self.mpc_actuator_limits
        self.enforce_slew_limits = bool(enforce_slew_limits)
        self.path_id = int(path_id)
        if self.match_run_py:
            self.traj_points = int(
                traj_points if traj_points != 2000 else DEFAULT_TRAJ_POINTS
            )
            self.max_traj_points = int(
                max_traj_points if max_traj_points != 800 else MAX_CONTROL_TRAJ_POINTS
            )
            if episode_seconds == 90.0:
                episode_seconds = DEFAULT_EPISODE_SECONDS
        else:
            self.traj_points = int(traj_points)
            self.max_traj_points = int(max_traj_points)
        self.episode_seconds = float(episode_seconds)
        self.sample_time = float(sample_time)
        self.sim_waves = bool(sim_waves)
        self.max_cross_track = float(max_cross_track)
        self.guidance_buffer_size = max(10, int(guidance_buffer_size))
        self.use_forward_buffer = bool(use_forward_buffer)
        self.tacking_guidance = bool(tacking_guidance)
        # Objective: "path" = cross-track path following; "marks" = round waypoints in order
        # (VMG-to-mark reward; the agent is free to tack between marks).
        self.objective = str(objective).strip().lower()
        # Reward shaping for the "path" objective:
        #   "track" = legacy cross-track + heading-alignment error shaping (glues to the line),
        #   "vmg"   = velocity-made-good-along-course dominant, soft cross-track band, wind-aware
        #             observation. The VMG reward pays off on EITHER tack, so the agent can learn
        #             to zig-zag upwind on its own instead of being punished for leaving the line.
        self.reward_mode = str(reward_mode).strip().lower()
        self.tiered_reward = bool(tiered_reward)
        self.reference_progress_mode = str(reference_progress_mode).strip().lower()
        self.mark_radius = float(mark_radius)
        self.n_marks = max(3, int(n_marks))
        self._committed_tack = None  # currently-held feasible tack heading (rad)
        self.randomize_wind = bool(randomize_wind)
        self.wind_mode = str(wind_mode).strip().lower()
        if wind_directions_deg is not None:
            self._wind_directions_rad = np.array(
                [float(d) * math.pi / 180.0 for d in wind_directions_deg],
                dtype=float,
            )
        else:
            self._wind_directions_rad = None
        self.wind_dir_spread_rad = float(wind_dir_spread_deg) * math.pi / 180.0
        self.wind_strength_jitter = float(wind_strength_jitter)
        self.wind_shift_during_episode = bool(wind_shift_during_episode)
        self.wind_shift_rate_rad_s = float(wind_shift_rate_deg_per_s) * math.pi / 180.0
        self._nominal_wind_strength = float(
            param_dict["simulator"]["initial"].get("wind_strength", 5.0)
        )
        self._nominal_wind_direction = (
            float(param_dict["simulator"]["initial"].get("wind_direction", 90.0))
            * math.pi
            / 180.0
        )
        self._episode_wind_shift_rate = 0.0
        self.curriculum_segment_m = (
            None if curriculum_segment_m is None else float(curriculum_segment_m)
        )
        # Target segment requested by a curriculum schedule; applied at the next reset()
        # so the trajectory is never swapped underneath a running episode.
        self._target_segment_m = self.curriculum_segment_m
        self.terminate_on_off_track = bool(terminate_on_off_track)
        self.terminate_on_stall = bool(terminate_on_stall)
        self._gust_gen = None
        self._gust_reset_interval = 0.0
        self._gust_last_reset_time = 0.0
        self._base_wind = None

        self.n_states = 14 if actor_dynamics else 12
        self.max_steps = max(1, int(self.episode_seconds / self.sample_time))
        if self.mpc_actuator_limits:
            self.max_rudder = self.MPC_RUDDER_LIMIT_RAD
            self.max_sail = self.MPC_SAIL_LIMIT_RAD
            self.min_sail = self.MPC_MIN_SAIL_RAD
            self.max_rudder_slew = self.MPC_RUDDER_SLEW_PER_STEP
            self.max_sail_slew = self.MPC_SAIL_SLEW_PER_STEP
        else:
            self.max_rudder = 85.0 * math.pi / 180.0
            self.max_sail = 0.92 * math.pi
            self.min_sail = 0.15 * math.pi
            self.max_rudder_slew = math.pi / 6.0
            self.max_sail_slew = math.pi / 4.0

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1 if self.sail_mode != "free" else 2,),
            dtype=np.float32,
        )
        self._sail_schedule: Optional[np.ndarray] = None
        # path mode: cross-track + ref-heading features (16 dims).
        # marks mode: bearing/distance to current and next mark (17 dims) so the policy can
        # reason about WHERE to go and discover tacking on its own.
        if self.objective == "marks":
            self._obs_dim = 17
        elif self.reward_mode == "vmg":
            # base 16 + [sin/cos(course-vs-wind), sin/cos(true-wind-angle)] so the policy can
            # tell when the desired course is upwind and which tack it is on.
            self._obs_dim = 20
        else:
            self._obs_dim = 16
        self.observation_space = spaces.Box(
            low=-np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            high=np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

        self._traj_xy: Optional[np.ndarray] = None
        self._path_geom = None
        self._path_closed = False
        self._integrator: Optional[_EulerIntegrator] = None
        self._env_template: Optional[list] = None
        self._step_count = 0
        self._path_s_progress = 0.0
        self._path_s_raw = 0.0
        self._path_s_signed = 0.0
        self._path_s_max = 0.0
        self._prev_s_progress = 0.0
        self._prev_rudder = 0.0
        self._prev_sail = 0.0
        self._prev_prev_rudder = 0.0
        self._prev_prev_sail = 0.0
        self._prev_track_err = 0.0
        self._episode_return = 0.0
        self._low_speed_steps = 0
        self._stuck_steps = 0
        self._checkpoint_tracker = None

        self._load_trajectory()
        self._env_template = self._make_env_template()
        if seed is not None:
            self.reset(seed=seed)

    def set_curriculum_segment_m(self, seg: Optional[float]) -> None:
        """Request a new curriculum segment length (m). None/<=0 means the full loop.

        The change is stored and only applied on the next reset(), so a vectorised
        training loop can grow the path without corrupting in-flight episodes.
        """
        if seg is None or float(seg) <= 0:
            self._target_segment_m = None
        else:
            self._target_segment_m = float(seg)

    def _load_trajectory(self):
        traj, _, _ = generate_global_trajectory(
            path_selected=self.path_id, N=self.traj_points
        )
        traj = np.asarray(traj, dtype=float)
        if traj.ndim == 2 and traj.shape[1] >= 2:
            traj = traj[:, :2]
        traj = downsample_trajectory(traj, self.max_traj_points)
        closed = infer_polyline_closed(traj)
        if self.curriculum_segment_m is not None and self.curriculum_segment_m > 0:
            traj, closed = truncate_trajectory_to_arc_length(
                traj, self.curriculum_segment_m, closed
            )
        self._path_closed = closed
        self._traj_xy = traj
        self._path_geom = prepare_polyline_geometry(traj, self._path_closed)
        self._build_marks()
        self._checkpoint_tracker = None

    def _build_marks(self) -> None:
        """Evenly arc-length-spaced marks along the trajectory."""
        geom = self._path_geom
        perim = max(float(getattr(geom, "perim", 0.0)), 1e-6)
        marks = []
        for i in range(self.n_marks):
            s = perim * (i / self.n_marks)
            mx, my, _ = point_at_arc_length_geom(geom, s)
            marks.append([mx, my])
        self._marks = np.asarray(marks, dtype=float)

    def _make_env_template(self) -> list:
        if self.match_run_py:
            return build_run_py_environment()

        wind_strength = float(param_dict["simulator"]["initial"].get("wind_strength", 5.0))
        wind_direction_deg = float(param_dict["simulator"]["initial"].get("wind_direction", 90.0))
        wind_direction = wind_direction_deg * math.pi / 180.0
        wind_x = wind_strength * math.cos(wind_direction)
        wind_y = wind_strength * math.sin(wind_direction)
        TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
        Wave = namedtuple("Wave", "length, direction, amplitude")

        wave_length = float(param_dict["simulator"]["initial"].get("wave_length", 2.0))
        wave_direction = float(param_dict["simulator"]["initial"].get("wave_direction", 0.0))
        wave_amplitude = float(param_dict["simulator"]["initial"].get("wave_amplitude", 0.0))
        if not self.sim_waves:
            wave_amplitude = 0.0

        wc_speed = float(param_dict["simulator"]["initial"].get("water_current_speed", 0.0))
        wc_dir_deg = float(param_dict["simulator"]["initial"].get("water_current_direction", 0.0))
        wc_dir = wc_dir_deg * math.pi / 180.0
        WaterCurrent = namedtuple("WaterCurrent", "x, y, speed, direction")
        water_current = WaterCurrent(
            wc_speed * math.cos(wc_dir),
            wc_speed * math.sin(wc_dir),
            wc_speed,
            wc_dir,
        )

        return [
            float(param_dict["simulator"]["initial"].get("sail_angle", 0.0)),
            0.0,
            TrueWind(wind_x, wind_y, wind_strength, wind_direction),
            Wave(wave_length, wave_direction, wave_amplitude),
            [],
            water_current,
        ]

    def _sync_simulation_environment(self, env_vec: list):
        """Copy template into module ``environment`` (physics reads this in ``solve()``)."""
        sim_module.environment[SAIL_ANGLE] = env_vec[SAIL_ANGLE]
        sim_module.environment[RUDDER_ANGLE] = env_vec[RUDDER_ANGLE]
        sim_module.environment[TRUE_WIND] = env_vec[TRUE_WIND]
        sim_module.environment[WAVE] = env_vec[WAVE]
        sim_module.environment[OBSTACLES] = env_vec[OBSTACLES]
        sim_module.environment[WATER_CURRENT] = env_vec[WATER_CURRENT]

    def _set_true_wind(self, strength: float, direction_rad: float) -> None:
        TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
        tw = TrueWind(
            strength * math.cos(direction_rad),
            strength * math.sin(direction_rad),
            float(strength),
            float(direction_rad),
        )
        sim_module.environment[TRUE_WIND] = tw

    def _sample_wind(self) -> tuple[float, float]:
        """Sample (strength, direction_rad) for a new episode."""
        rng = self.np_random
        direction = float(self._nominal_wind_direction)
        strength = float(self._nominal_wind_strength)

        if self._wind_directions_rad is not None and len(self._wind_directions_rad) > 0:
            if self.randomize_wind:
                direction = float(rng.choice(self._wind_directions_rad))
            else:
                direction = float(self._wind_directions_rad[0])
        elif self.randomize_wind:
            if self.wind_mode == "full":
                direction = float(rng.uniform(0.0, 2.0 * math.pi))
            else:
                direction += float(
                    rng.uniform(-self.wind_dir_spread_rad, self.wind_dir_spread_rad)
                )

        if self.randomize_wind:
            jitter = max(0.0, self.wind_strength_jitter)
            strength *= float(rng.uniform(1.0 - jitter, 1.0 + jitter))
        if self.wind_shift_during_episode:
            sign = float(rng.choice([-1.0, 1.0]))
            rate = abs(self.wind_shift_rate_rad_s)
            if rate < 1e-9:
                rate = math.radians(0.5)
            self._episode_wind_shift_rate = sign * rate
        else:
            self._episode_wind_shift_rate = 0.0
        return max(0.5, strength), direction

    def _maybe_shift_wind(self) -> None:
        if abs(self._episode_wind_shift_rate) < 1e-12:
            return
        tw = sim_module.environment[TRUE_WIND]
        new_dir = float(tw.direction) + self._episode_wind_shift_rate * self.sample_time
        self._set_true_wind(float(tw.strength), new_dir)

    def _initial_state(self) -> np.ndarray:
        x0 = np.zeros(self.n_states, dtype=float)
        gt = self._traj_xy
        yaw0 = 0.0
        if gt is not None and gt.shape[0] >= 2:
            x0[POS_X] = float(gt[0, 0])
            x0[POS_Y] = float(gt[0, 1])
            dx = float(gt[1, 0]) - x0[POS_X]
            dy = float(gt[1, 1]) - x0[POS_Y]
            if math.hypot(dx, dy) > 1e-6:
                yaw0 = math.atan2(dy, dx)
                x0[YAW] = yaw0
        # Initial speed: run.py starts at rest; RL default uses a small push to escape local minima.
        if self.match_run_py:
            v0 = 0.0
        else:
            v0 = 1.2
        x0[VEL_X] = v0 * math.cos(yaw0)
        x0[VEL_Y] = v0 * math.sin(yaw0)
        if actor_dynamics:
            x0[SAIL_STATE] = 48.0 * math.pi / 180.0
            x0[RUDDER_STATE] = 0.0
        return x0

    def _resolve_sail_command(self, state: np.ndarray, sail_from_action: float) -> float:
        if self.sail_mode == "apparent_wind":
            return sail_from_apparent_wind(
                state, min_sail=self.min_sail, max_sail=self.max_sail
            )
        if self.sail_mode == "aw_lut":
            return sail_from_aw_lut(
                state,
                min_sail=self.min_sail,
                max_sail=self.max_sail,
                last_sail=self._prev_sail,
            )
        if self.sail_mode == "schedule":
            if self._sail_schedule is None:
                self._sail_schedule = make_predefined_sail_schedule(
                    self.episode_seconds, self.sample_time
                )
            return float(
                np.clip(
                    schedule_sail_at(self._sail_schedule, self._step_count),
                    self.min_sail,
                    self.max_sail,
                )
            )
        return sail_from_action

    def _actions_to_commands(self, action: np.ndarray, state: np.ndarray) -> tuple[float, float]:
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        rudder = float(a[0]) * self.max_rudder
        if self.sail_mode == "free":
            sail = self.min_sail + 0.5 * (float(a[1]) + 1.0) * (self.max_sail - self.min_sail)
        else:
            sail = self._resolve_sail_command(state, self._prev_sail)
        return rudder, sail

    def _finalize_commands(self, rudder_cmd: float, sail_cmd: float) -> tuple[float, float]:
        """Clip to actuator limits and optional per-step slew (MPC / plant matched)."""
        if self.enforce_slew_limits:
            rudder_cmd = self._prev_rudder + float(
                np.clip(
                    rudder_cmd - self._prev_rudder,
                    -self.max_rudder_slew,
                    self.max_rudder_slew,
                )
            )
            sail_cmd = self._prev_sail + float(
                np.clip(
                    sail_cmd - self._prev_sail,
                    -self.max_sail_slew,
                    self.max_sail_slew,
                )
            )
        rudder_cmd = float(np.clip(rudder_cmd, -self.max_rudder, self.max_rudder))
        sail_cmd = float(np.clip(sail_cmd, self.min_sail, self.max_sail))
        return rudder_cmd, sail_cmd

    def _control_rate_penalty(self, rudder_cmd: float, sail_cmd: float) -> float:
        """Penalty on command change (Δu) and rate-of-change (Δ²u), normalised per actuator."""
        scale_r = max(self.max_rudder, 1e-6)
        scale_s = max(self.max_sail - self.min_sail, 1e-6)
        d_rudder = abs(rudder_cmd - self._prev_rudder) / scale_r
        d_sail = abs(sail_cmd - self._prev_sail) / scale_s
        d_rudder_prev = abs(self._prev_rudder - self._prev_prev_rudder) / scale_r
        d_sail_prev = abs(self._prev_sail - self._prev_prev_sail) / scale_s
        dd_rudder = abs(d_rudder - d_rudder_prev)
        dd_sail = abs(d_sail - d_sail_prev)
        if self.mpc_actuator_limits:
            k1, k2, k3, k4 = (
                self.K_UDOT_MPC,
                self.K_UDOT2_MPC,
                self.K_UDDOT_MPC,
                self.K_UDDOT2_MPC,
            )
        else:
            k1, k2, k3, k4 = self.K_UDOT, self.K_UDOT2, self.K_UDDOT, self.K_UDDOT2
        return (
            k1 * (d_rudder + d_sail)
            + k2 * (d_rudder * d_rudder + d_sail * d_sail)
            + k3 * (dd_rudder + dd_sail)
            + k4 * (dd_rudder * dd_rudder + dd_sail * dd_sail)
        )

    def _guidance_errors(
        self, state: np.ndarray, *, advance_checkpoint: bool = True
    ) -> dict[str, float]:
        assert self._path_geom is not None
        px, py = float(state[POS_X]), float(state[POS_Y])
        yaw = float(state[YAW])
        speed = math.hypot(float(state[VEL_X]), float(state[VEL_Y]))

        # Capture progress BEFORE updating it, so ds_forward is a true per-step delta.
        s_before = float(self._path_s_progress)
        lookahead = max(10.0, speed * 5.0)
        perim = max(self._path_geom.perim, 1e-6)
        s_cap = None
        if self._checkpoint_tracker is not None:
            s_cap = self._checkpoint_tracker.target_arc_length(self._path_geom, s_before)

        if self._checkpoint_tracker is not None:
            geom = self._path_geom
            lx, ly, _, _, _, ref_h = lookahead_polyline_target(
                geom, px, py, lookahead, s_before, s_cap=s_cap
            )
        elif self.use_forward_buffer and self._path_closed:
            # Build a LOCAL open polyline (next N waypoints). Guidance (cross-track,
            # lookahead, heading) is computed entirely in the buffer's local arc-length
            # coordinates -- we must NOT feed the global s_progress into the local geom,
            # otherwise the lookahead snaps to the buffer end and cross-track explodes.
            local_traj, _, _ = forward_path_buffer(
                self._path_geom, px, py, self.guidance_buffer_size, self._path_s_raw
            )
            geom = prepare_polyline_geometry(local_traj, closed=False)
            lx, ly, _, _, _, ref_h = lookahead_polyline_target(
                geom, px, py, lookahead, None
            )
        else:
            geom = self._path_geom
            s_hint = s_before
            if self.reference_progress_mode == "instant" and not self._path_closed:
                s_hint = None
            lx, ly, _, _, _, ref_h = lookahead_polyline_target(
                geom, px, py, lookahead, s_hint, s_cap=s_cap
            )

        # True cross-track = perpendicular distance to the nearest point on the path.
        s_near, _, _ = project_point_on_polyline_geom(geom, px, py)
        nx, ny, _ = point_at_arc_length_geom(geom, s_near)
        cross_track = math.hypot(px - nx, py - ny)

        # Path tangent + SIGNED cross-track (which side of the line the boat is on). The sign
        # tells a tacking policy which way it has been pushed off course.
        t_near = tangent_heading_at_arc_length_geom(geom, s_near)
        signed_ct = -(px - nx) * math.sin(t_near) + (py - ny) * math.cos(t_near)

        # True-wind angle relative to the boat (TWA). The wind VELOCITY points toward
        # `wind.direction`, so the wind blows FROM (direction + pi). When the boat heading
        # equals that, the boat points dead upwind (TWA = 0) -- the middle of the no-go
        # zone where a sailboat cannot make way. |TWA| ~ pi means running downwind.
        wind = sim_module.environment[TRUE_WIND]
        wind_from = float(wind.direction) + math.pi
        twa = wrap_pi(yaw - wind_from)

        # ---- Tacking-aware guidance ----------------------------------------------------
        # If the path direction itself points into the no-go cone, a sailboat cannot hold
        # that heading. Replace the reference with the closest-hauled feasible heading on a
        # tack (path_dir clamped to +/- NOGO_HALF_ANGLE off dead-upwind), switching tacks
        # with corridor hysteresis so the boat zig-zags upwind while staying near the path.
        ref_used = ref_h
        course_off_wind = wrap_pi(ref_h - wind_from)
        course_off_upwind = abs(course_off_wind)
        # In VMG mode we do NOT hand the policy a feasible heading; it must discover tacking
        # from the velocity-made-good reward, so the reference stays the true path tangent.
        if (
            self.tacking_guidance
            and self.reward_mode != "vmg"
            and course_off_upwind < self.NOGO_HALF_ANGLE
        ):
            h_plus = wrap_pi(wind_from + self.NOGO_HALF_ANGLE)
            h_minus = wrap_pi(wind_from - self.NOGO_HALF_ANGLE)
            if self._committed_tack is None or abs(signed_ct) > self.TACK_CORRIDOR_M:
                # Pick the close-hauled heading that steers the boat back toward the path
                # (normal velocity component = sin(h - tangent)).
                want = -1.0 if signed_ct > 0 else 1.0
                if want * math.sin(wrap_pi(h_plus - t_near)) >= want * math.sin(
                    wrap_pi(h_minus - t_near)
                ):
                    self._committed_tack = h_plus
                else:
                    self._committed_tack = h_minus
            ref_used = self._committed_tack
        else:
            self._committed_tack = None
        heading_err = wrap_pi(ref_used - yaw)

        # Forward progress along the loop, tracked as a SIGNED running arc length from the
        # wrapped delta of the raw global projection (bounded to a physically reachable step).
        # The reward only credits *genuinely new* ground (beyond the furthest point reached),
        # so spinning/circling in place earns no progress reward and lap% can't be inflated.
        s_raw, _, _ = project_point_on_polyline_geom(self._path_geom, px, py)
        lap_reset = False
        checkpoint_captured = False
        checkpoint_info: dict | None = None
        if self._checkpoint_tracker is not None and advance_checkpoint:
            checkpoint_info = self._checkpoint_tracker.update(px, py)
        if self._path_closed:
            s_aligned = align_arc_to_forward_progress(s_raw, s_before, perim)
            start_xy = (
                float(self._path_geom.traj[0, 0]),
                float(self._path_geom.traj[0, 1]),
            )
            if checkpoint_info and checkpoint_info["captured"]:
                checkpoint_captured = True
                # Only wrap s_progress after a FULL lap. Resetting on every vertex
                # made local plans jump back to the start while the boat sat at a corner.
                lap_reset = bool(checkpoint_info.get("lap_completed"))
            elif self._checkpoint_tracker is None and crossed_lap_start_vertex(
                s_before, s_aligned, perim, px, py, start_xy
            ):
                lap_reset = True
            if lap_reset:
                if checkpoint_captured and checkpoint_info is not None:
                    s_at = arc_length_at_xy_forward(
                        self._path_geom,
                        *self._checkpoint_tracker.checkpoints[
                            int(checkpoint_info["checkpoint_idx"])
                        ],
                        s_before,
                    )
                    self._path_s_raw = float(s_at) % perim
                else:
                    self._path_s_raw = float(s_aligned) % perim
                self._path_s_signed = 0.0
                self._path_s_max = 0.0
                self._path_s_progress = 0.0
                ds_forward = 0.0
        if not lap_reset:
            d_raw = s_raw - self._path_s_raw
            if self._path_closed:
                if d_raw < -0.5 * perim:
                    d_raw += perim
                elif d_raw > 0.5 * perim:
                    d_raw -= perim
            ds_cap = speed * self.sample_time * 1.5 + 0.5
            d_raw = float(min(max(-ds_cap, d_raw), ds_cap))
            self._path_s_raw = float(s_raw)
            self._path_s_signed = float(self._path_s_signed) + d_raw
            ds_forward = max(0.0, self._path_s_signed - self._path_s_max)
            self._path_s_max = max(self._path_s_max, self._path_s_signed)
            self._path_s_progress = float(self._path_s_max)

        # Velocity made good along the COURSE (path tangent). This is positive on either tack
        # as long as the boat gains ground along the path, and ~0 when pointed dead upwind
        # (where the boat stalls), so maximising it naturally drives close-hauled tacking.
        vmg_path = min(speed, HULL_SPEED) * math.cos(wrap_pi(yaw - t_near))

        # Upwind blend factor: 1 when the desired course is inside the no-go cone (must tack),
        # ramping to 0 once the course is sailable. Only used in reward_mode="vmg".
        if self.reward_mode == "vmg":
            edge = self.NOGO_HALF_ANGLE + self.UPWIND_RAMP
            tack_alpha = float(
                np.clip((edge - abs(course_off_wind)) / self.UPWIND_RAMP, 0.0, 1.0)
            )
        else:
            tack_alpha = 0.0

        return {
            "cross_track": cross_track,
            "signed_cross_track": float(signed_ct),
            "heading_err": heading_err,
            "speed": speed,
            "ref_heading": ref_used,
            "path_tangent": float(t_near),
            "course_off_wind": float(course_off_wind),
            "tack_alpha": float(tack_alpha),
            "vmg_path": float(vmg_path),
            "lookahead_x": lx,
            "lookahead_y": ly,
            "ds_forward": float(ds_forward),
            "s_progress": float(self._path_s_progress),
            "yaw_rate": float(state[YAW_RATE]),
            "roll": float(state[ROLL]),
            "twa": float(twa),
            "checkpoint_idx": int(
                self._checkpoint_tracker.idx if self._checkpoint_tracker is not None else -1
            ),
            "checkpoints_captured": int(
                self._checkpoint_tracker.captures_total
                if self._checkpoint_tracker is not None
                else 0
            ),
            "checkpoint_captured": bool(checkpoint_captured),
        }

    # ---- Reward weights (MPC-style stage cost + potential-based error shaping) ----
    K_CT = 0.5           # cross-track weight in the combined error (softened: don't glue to
                         # the line so the boat is free to swing wide on a tack)
    K_YAW_ERR = 8.0      # heading-error weight inside the combined tracking error (m per rad)
    K_ERR_SHAPE = 5.0    # gain on error REDUCTION   (paper-style 10*(|e_t|-|e_t+1|))
    K_PROGRESS = 10.0    # drive the boat AROUND the loop (uses anti-circle NET progress)
    K_VMG = 0.2          # keep moving forward along the path
    K_ROLL = 2.0         # penalise high roll (capsize avoidance); NOT 1/|roll|
    # Control smoothness (first + second difference of rudder/sail commands).
    K_UDOT = 0.5         # |Δu| linear (legacy / non-MPC limits)
    K_UDOT2 = 1.0        # |Δu|² quadratic
    K_UDDOT = 0.25       # |Δ²u| linear (rate-of-change of rate)
    K_UDDOT2 = 0.5       # |Δ²u|² quadratic
    # Stronger shaping when ``mpc_actuator_limits`` (aligned with MPC ``R_delta`` intent).
    K_UDOT_MPC = 1.5
    K_UDOT2_MPC = 3.0
    K_UDDOT_MPC = 1.0
    K_UDDOT2_MPC = 2.0
    # Tiered tracking reward (paper part 3): bonus when errors are small, extra penalty when
    # excessively large. Scaled by (1 - tack_alpha) in VMG mode so upwind tacking is not
    # punished for the wide cross-track / off-tangent headings a tack requires.
    TIGHT_CT_M = 5.0       # cross-track below this AND ...
    TIGHT_HE_RAD = 0.15      # ... heading err below this (~8.6 deg) -> precision bonus
    BONUS_TIGHT = 0.5        # per-step reward in the tight zone
    LARGE_CT_M = 40.0        # escalating penalty beyond this cross-track (m)
    K_LARGE_CT = 0.15        # per metre over LARGE_CT_M
    LARGE_HE_RAD = 0.5       # escalating penalty beyond this heading err (~29 deg)
    K_LARGE_HE = 1.0         # per radian over LARGE_HE_RAD
    STALL_SPEED = 0.3
    STALL_PEN = 0.5
    NOGO_HALF_ANGLE = math.pi / 4.0  # +/-45 deg no-go zone around dead upwind
    K_NOGO = 1.5         # penalty for pointing inside the no-go zone (encourages tacking)
    TACK_CORRIDOR_M = 15.0  # cross-track corridor before switching tacks (hysteresis)
    # ---- VMG reward-mode weights (reward_mode="vmg") -------------------------------------
    # Velocity-made-good-along-course is the dense driver; cross-track is only a SOFT band so
    # the boat is free to swing wide on a tack. There is NO heading-alignment term (that is
    # what punished tacking in "track" mode).
    # Corrected hybrid: KEEP the proven track-mode reward (potential-based error shaping) and
    # only modify it on legs whose desired course points into the no-go cone. A blend factor
    # alpha in [0,1] (0 = feasible/reaching leg, 1 = dead-upwind leg) (a) relaxes the cross-
    # track + heading weights inside the tracking error so the boat may swing wide and point
    # off-tangent to tack, and (b) adds a VMG-along-course bonus to drive forward on the tack.
    K_VMG_PATH = 3.0         # alpha-scaled velocity-made-good bonus on upwind legs
    CT_RELAX_UPWIND = 0.85   # fraction the cross-track weight is relaxed by on a full upwind leg
    UPWIND_RAMP = 0.35       # rad: ramp width above the no-go half-angle for the upwind blend
    VMG_MAX_CT_M = 120.0  # off-track termination distance in VMG mode (generous, for tacking)
    # ---- Mark-rounding (Option A) weights: reward NET approach to the next mark + capture.
    # No cross-track term, so the boat is free to zig-zag/tack between marks on its own.
    K_APPROACH = 3.0     # reward per metre of net closing distance to the current mark
    MARK_BONUS = 100.0   # one-off reward for rounding a mark (capturing it)
    MARK_VMG = 1.5       # closing-rate reward (speed toward the mark) -> build boat speed
    # Anti-spin: without this the goal-point policy collapses to pirouetting in place
    # (yaw cycling +/-180 deg, no translation). Penalise sustained yaw rate so the boat must
    # commit to a heading and actually sail toward the goal.
    K_SPIN = 1.0
    SPIN_TOL = 0.4       # rad/s of yaw rate tolerated before the penalty kicks in
    # Training: terminate only if the boat is truly lost.
    MAX_MARK_DIST_M = 600.0
    # Anti-park: punish sailing around (boat_path grows) WITHOUT net loop progress, the
    # degenerate "glue to the line and tack in place" behaviour. Triggered when the boat is
    # moving but net furthest-progress has stalled for PARK_GRACE steps.
    PARK_DS_M = 0.03     # per-step net progress (m) below which the boat counts as stalled
    PARK_GRACE = 20      # steps of no-progress tolerated before the penalty ramps in
    PARK_PEN_SLOPE = 0.02   # gentler than the over-aggressive last run (was 0.05)
    PARK_PEN_MAX = 0.5      # cap the anti-park penalty so it nudges, not dominates (was 2.0)

    def _combined_track_error(self, err: dict[str, float]) -> float:
        """MPC-like stage error: softened cross-track + weighted yaw error.

        On upwind legs (tack_alpha>0, VMG mode only) the cross-track weight is relaxed and the
        heading-to-tangent weight is faded out, so the potential-based shaping no longer fights
        the boat for swinging wide / pointing off-tangent to tack.
        """
        alpha = float(err.get("tack_alpha", 0.0))
        ct_w = self.K_CT * (1.0 - self.CT_RELAX_UPWIND * alpha)
        yaw_w = self.K_YAW_ERR * (1.0 - alpha)
        return ct_w * float(err["cross_track"]) + yaw_w * abs(float(err["heading_err"]))

    def _tiered_track_reward(self, err: dict[str, float]) -> float:
        """Bonus for tight tracking; escalating penalty when errors are excessively large."""
        if not self.tiered_reward:
            return 0.0
        ct = float(err["cross_track"])
        he = abs(float(err["heading_err"]))
        scale = 1.0 - float(err.get("tack_alpha", 0.0))

        bonus = 0.0
        if scale > 0.0 and ct < self.TIGHT_CT_M and he < self.TIGHT_HE_RAD:
            bonus = self.BONUS_TIGHT * scale

        penalty = 0.0
        if ct > self.LARGE_CT_M:
            penalty += self.K_LARGE_CT * (ct - self.LARGE_CT_M) * scale
        if he > self.LARGE_HE_RAD:
            penalty += self.K_LARGE_HE * (he - self.LARGE_HE_RAD) * scale

        return bonus - penalty

    def _compute_reward(self, err: dict[str, float], rudder_cmd: float, sail_cmd: float) -> float:
        speed = err["speed"]
        ds = err["ds_forward"]
        roll = float(err.get("roll", 0.0))
        vmg = min(speed, HULL_SPEED) * math.cos(err["heading_err"])

        # Potential-based error-reduction term: reward shrinking the combined tracking error
        # e = cross_track + K_YAW*|yaw_err|. This telescopes to e_0 - e_T over an episode, so
        # it gives a dense gradient toward the path but CANNOT be farmed by circling.
        e_now = self._combined_track_error(err)
        r_track = self.K_ERR_SHAPE * (self._prev_track_err - e_now)
        self._prev_track_err = e_now

        udot_pen = self._control_rate_penalty(rudder_cmd, sail_cmd)

        reward = (
            r_track
            + self.K_PROGRESS * ds            # NET loop progress dominates the stage cost
            + self.K_VMG * vmg                # keep moving along the course
            - self.K_ROLL * roll * roll       # avoid high roll
            - udot_pen
            + self._tiered_track_reward(err)  # paper part 3: tight bonus / large-error penalty
        )

        # VMG mode: on upwind legs add a velocity-made-good-along-course bonus so the boat is
        # rewarded for sailing fast on a tack (where the relaxed tracking error no longer pulls
        # it onto the unsailable line). Zero on feasible legs (alpha=0) -> identical to baseline.
        if self.reward_mode == "vmg":
            reward += (
                float(err.get("tack_alpha", 0.0))
                * self.K_VMG_PATH
                * float(err.get("vmg_path", 0.0))
            )

        # No-go zone penalty: a sailboat cannot make way within ~45 deg of dead upwind.
        # Penalise (depth-scaled) pointing inside that cone so the policy bears away and
        # TACKS instead of stalling head-to-wind. The penalty is modest so a quick tack
        # through the eye of the wind is still allowed.
        nogo_depth = self.NOGO_HALF_ANGLE - abs(float(err.get("twa", math.pi)))
        if nogo_depth > 0.0:
            reward -= self.K_NOGO * nogo_depth

        # Anti-park: if the boat keeps moving but makes no NET loop progress, ramp a penalty.
        # This kills the "hug the line and tack in place" optimum (boat_path large, lap ~0).
        if ds < self.PARK_DS_M:
            self._stuck_steps += 1
        else:
            self._stuck_steps = max(0, self._stuck_steps - 2)
        if self._stuck_steps > self.PARK_GRACE:
            reward -= min(
                self.PARK_PEN_MAX,
                self.PARK_PEN_SLOPE * (self._stuck_steps - self.PARK_GRACE),
            )

        # Bounded "must keep moving" penalty (replaces the singular 1/|vx| idea).
        if speed < self.STALL_SPEED:
            reward -= self.STALL_PEN
        return float(reward)

    # ------------------------------------------------------------------ marks mode
    def _mark_errors(self, state: np.ndarray, advance: bool = True) -> dict[str, float]:
        """Bearing/distance to the current and next mark, plus capture bookkeeping.

        With ``advance=True`` (every step) the target mark is advanced when captured and a
        lap is credited after rounding the full set. ``advance=False`` (reset) is read-only.
        """
        px, py = float(state[POS_X]), float(state[POS_Y])
        yaw = float(state[YAW])
        speed = math.hypot(float(state[VEL_X]), float(state[VEL_Y]))
        n = int(self._marks.shape[0])

        mx, my = self._marks[self._mark_idx]
        dx, dy = mx - px, my - py
        dist = math.hypot(dx, dy)
        bearing_rel = wrap_pi(math.atan2(dy, dx) - yaw)

        ds_approach = float(self._dist_to_mark_prev - dist)
        captured = dist < self.mark_radius

        if advance:
            self._dist_to_mark_prev = dist
            if captured:
                self._mark_captures_total += 1
                self._mark_idx = (self._mark_idx + 1) % n
                nmx, nmy = self._marks[self._mark_idx]
                self._dist_to_mark_prev = math.hypot(nmx - px, nmy - py)
                self._dist_at_target_start = max(self._dist_to_mark_prev, 1.0)

        nxt = (self._mark_idx + 1) % n
        nmx, nmy = self._marks[nxt]
        dnx, dny = nmx - px, nmy - py
        dist_next = math.hypot(dnx, dny)
        bearing_next_rel = wrap_pi(math.atan2(dny, dnx) - yaw)

        # Path cross-track is kept for REPORTING/plots only (not used in the mark reward).
        s_near, _, _ = project_point_on_polyline_geom(self._path_geom, px, py)
        nx, ny, _ = point_at_arc_length_geom(self._path_geom, s_near)
        cross_track = math.hypot(px - nx, py - ny)

        wind = sim_module.environment[TRUE_WIND]
        twa = wrap_pi(yaw - (float(wind.direction) + math.pi))

        frac = float(
            np.clip(
                (self._dist_at_target_start - dist) / max(self._dist_at_target_start, 1.0),
                0.0,
                1.0,
            )
        )
        lap_progress = (self._mark_captures_total + frac) / float(n)

        return {
            "dist_to_mark": dist,
            "bearing_to_mark": bearing_rel,
            "dist_to_next": dist_next,
            "bearing_to_next": bearing_next_rel,
            "ds_approach": ds_approach,
            "captured": bool(captured if advance else False),
            "speed": speed,
            "roll": float(state[ROLL]),
            "yaw_rate": float(state[YAW_RATE]),
            "twa": float(twa),
            "cross_track": cross_track,
            "heading_err": bearing_rel,
            "lap_progress": float(lap_progress),
        }

    def _compute_reward_marks(
        self, merr: dict[str, float], rudder_cmd: float, sail_cmd: float
    ) -> float:
        speed = merr["speed"]
        roll = float(merr["roll"])
        ds = merr["ds_approach"]
        vmg = min(speed, HULL_SPEED) * math.cos(merr["bearing_to_mark"])

        udot_pen = self._control_rate_penalty(rudder_cmd, sail_cmd)

        reward = (
            self.K_APPROACH * ds              # NET closing distance to the mark (telescopes)
            + self.MARK_VMG * vmg             # head toward the mark
            - self.K_ROLL * roll * roll
            - udot_pen
        )
        if merr["captured"]:
            reward += self.MARK_BONUS

        # Anti-spin: penalise sustained yaw rate so the boat can't farm a "pirouette in place"
        # optimum -- it must commit to a heading and actually sail toward the goal.
        yaw_rate = abs(float(merr.get("yaw_rate", 0.0)))
        reward -= self.K_SPIN * max(0.0, yaw_rate - self.SPIN_TOL)

        nogo_depth = self.NOGO_HALF_ANGLE - abs(float(merr.get("twa", math.pi)))
        if nogo_depth > 0.0:
            reward -= self.K_NOGO * nogo_depth

        # Anti-park on net approach (gentle): don't sit still between marks.
        if ds < self.PARK_DS_M:
            self._stuck_steps += 1
        else:
            self._stuck_steps = max(0, self._stuck_steps - 2)
        if self._stuck_steps > self.PARK_GRACE:
            reward -= min(
                self.PARK_PEN_MAX,
                self.PARK_PEN_SLOPE * (self._stuck_steps - self.PARK_GRACE),
            )

        if speed < self.STALL_SPEED:
            reward -= self.STALL_PEN
        return float(reward)

    def _obs_marks(
        self, state: np.ndarray, merr: dict[str, float], rudder_cmd: float, sail_cmd: float
    ) -> np.ndarray:
        yaw = float(state[YAW])
        wind = sim_module.environment[TRUE_WIND]
        aw = calculate_apparent_wind(
            yaw, float(state[VEL_X]), float(state[VEL_Y]), wind, float(state[ROLL])
        )
        speed_norm = merr["speed"] / max(HULL_SPEED, 0.5)
        wd = float(wind.direction)
        return np.array(
            [
                min(merr["dist_to_mark"] / 200.0, 5.0),
                math.sin(merr["bearing_to_mark"]),
                math.cos(merr["bearing_to_mark"]),
                min(merr["dist_to_next"] / 200.0, 5.0),
                math.sin(merr["bearing_to_next"]),
                math.cos(merr["bearing_to_next"]),
                speed_norm,
                math.sin(yaw),
                math.cos(yaw),
                math.sin(float(aw.angle)),
                math.cos(float(aw.angle)),
                float(aw.speed) / max(float(wind.strength), 0.5),
                math.sin(wd),
                math.cos(wd),
                rudder_cmd / self.max_rudder,
                sail_cmd / self.max_sail,
                float(np.clip(float(state[YAW_RATE]) / 1.5, -5.0, 5.0)),
            ],
            dtype=np.float32,
        )

    def _init_mark_state(self, x0: np.ndarray) -> None:
        px, py = float(x0[POS_X]), float(x0[POS_Y])
        n = int(self._marks.shape[0])
        dists = [math.hypot(self._marks[i, 0] - px, self._marks[i, 1] - py) for i in range(n)]
        nearest = int(np.argmin(dists))
        # Target the mark AHEAD of the start so the boat rounds the loop in order.
        self._mark_idx = (nearest + 1) % n
        self._mark_captures_total = 0
        self._dist_to_mark_prev = math.hypot(
            self._marks[self._mark_idx, 0] - px, self._marks[self._mark_idx, 1] - py
        )
        self._dist_at_target_start = max(self._dist_to_mark_prev, 1.0)

    def _apply_gusts(self) -> None:
        if not self.match_run_py or self._gust_gen is None or self._base_wind is None:
            return
        tw, self._gust_last_reset_time = apply_run_py_gusts(
            self._gust_gen,
            self._base_wind,
            sample_time=self.sample_time,
            sim_time=float(self._integrator.t),
            last_reset_time=self._gust_last_reset_time,
            reset_interval=self._gust_reset_interval,
        )
        sim_module.environment[TRUE_WIND] = tw

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Apply any pending curriculum change at the episode boundary.
        if self._target_segment_m != self.curriculum_segment_m:
            self.curriculum_segment_m = self._target_segment_m
            self._load_trajectory()
        env_vec = copy.deepcopy(self._env_template)
        self._sync_simulation_environment(env_vec)
        w_strength, w_dir = self._sample_wind()
        self._set_true_wind(w_strength, w_dir)
        TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
        self._base_wind = TrueWind(
            w_strength * math.cos(w_dir),
            w_strength * math.sin(w_dir),
            float(w_strength),
            float(w_dir),
        )
        self._gust_gen, self._gust_reset_interval = create_gust_generator()
        self._gust_last_reset_time = 0.0
        if hasattr(self._gust_gen, "bind"):
            # Buoy disturbance: waves follow the same episode's wind and are
            # anchored to this episode's wind heading (relative angles kept).
            sim_module.environment[sim_module.WAVE] = self._gust_gen.bind(w_dir)
        sim_module.environment[SAIL_ANGLE] = 48.0 * math.pi / 180.0
        sim_module.environment[RUDDER_ANGLE] = 0.0

        x0 = self._initial_state()
        # Start floating on the local wave. z = 0 with the surface already
        # displaced leaves the hull clear of the water on the first step.
        if (
            os.environ.get("SAILBOAT_ROLL_DOF", "0") == "1"
            and getattr(sim_module, "PLANT", "shipped") == "fixed"
        ):
            wave = sim_module.environment[sim_module.WAVE]
            surface = getattr(wave, "surface", None)
            if callable(surface):
                eta, _, _ = surface(float(x0[sim_module.POS_X]), float(x0[sim_module.POS_Y]), 0.0)
                x0[sim_module.POS_Z] = float(eta)
        if self.match_run_py and not self.fast_integrator:
            self._integrator = _DopriIntegrator(_plant_deq(), x0, 0.0)
        else:
            self._integrator = _EulerIntegrator(_plant_deq())
            self._integrator.set_initial_value(x0, 0.0)
        self._step_count = 0
        self._path_s_progress = 0.0
        self._path_s_signed = 0.0
        self._path_s_max = 0.0
        self._stuck_steps = 0
        self._committed_tack = None
        # Seed the raw projection at the start position so the first step's progress
        # delta is ~0 (no spurious jump across the closed-loop seam).
        s0_raw, _, _ = project_point_on_polyline_geom(
            self._path_geom, float(x0[POS_X]), float(x0[POS_Y])
        )
        self._path_s_raw = float(s0_raw)
        self._prev_s_progress = 0.0
        self._prev_rudder = 0.0
        self._prev_prev_rudder = 0.0
        self._prev_sail = sim_module.environment[SAIL_ANGLE]
        self._prev_prev_sail = float(self._prev_sail)
        self._episode_return = 0.0
        self._low_speed_steps = 0

        if self._checkpoint_tracker is not None:
            self._checkpoint_tracker.init_from_boat(float(x0[POS_X]), float(x0[POS_Y]))

        if self.objective == "marks":
            self._init_mark_state(x0)
            merr = self._mark_errors(x0, advance=False)
            obs = self._obs_marks(x0, merr, 0.0, self._prev_sail)
        else:
            err = self._guidance_errors(x0, advance_checkpoint=False)
            # Seed the error potential so the first step's error-reduction term is consistent.
            self._prev_track_err = self._combined_track_error(err)
            obs = self._obs_from_err(x0, err, 0.0, self._prev_sail)
        tw = sim_module.environment[TRUE_WIND]
        return obs, {
            "episode_return": 0.0,
            "wind_strength": float(tw.strength),
            "wind_direction_deg": float(math.degrees(tw.direction)),
        }

    def step(self, action):
        assert self._integrator is not None
        if not self.match_run_py:
            self._maybe_shift_wind()
        self._apply_gusts()
        rudder_cmd, sail_cmd = self._actions_to_commands(action, self._integrator.y)
        rudder_cmd, sail_cmd = self._finalize_commands(rudder_cmd, sail_cmd)
        sim_module.environment[RUDDER_ANGLE] = rudder_cmd
        sim_module.environment[SAIL_ANGLE] = sail_cmd

        self._integrator.integrate(self._integrator.t + self.sample_time)
        state = self._integrator.y
        self._step_count += 1

        tw = sim_module.environment[TRUE_WIND]
        perim = max(self._path_geom.perim, 1e-6)

        if self.objective == "marks":
            merr = self._mark_errors(state, advance=True)
            reward = self._compute_reward_marks(merr, rudder_cmd, sail_cmd)
            self._episode_return += reward
            self._prev_prev_rudder = self._prev_rudder
            self._prev_prev_sail = self._prev_sail
            self._prev_rudder = rudder_cmd
            self._prev_sail = sail_cmd

            if merr["speed"] < 0.25:
                self._low_speed_steps += 1
            else:
                self._low_speed_steps = 0

            terminated = False
            if self.terminate_on_off_track and merr["dist_to_mark"] > self.MAX_MARK_DIST_M:
                terminated = True
            if self.terminate_on_stall and self._low_speed_steps > 800:
                terminated = True
            truncated = bool(self._step_count >= self.max_steps)

            obs = self._obs_marks(state, merr, rudder_cmd, sail_cmd)
            info = {
                "cross_track": merr["cross_track"],
                "heading_err": merr["heading_err"],
                "speed": merr["speed"],
                "ds_forward": merr["ds_approach"],
                "dist_to_mark": merr["dist_to_mark"],
                "mark_idx": int(self._mark_idx),
                "marks_captured": int(self._mark_captures_total),
                "yaw_rate": merr.get("yaw_rate", 0.0),
                "roll": merr.get("roll", 0.0),
                "lap_progress": float(merr["lap_progress"]),
                "path_perimeter_m": float(perim),
                "episode_return": self._episode_return,
                "wind_strength": float(tw.strength),
                "wind_direction_deg": float(math.degrees(tw.direction)),
            }
            return obs, reward, terminated, truncated, info

        err = self._guidance_errors(state)
        reward = self._compute_reward(err, rudder_cmd, sail_cmd)
        self._episode_return += reward
        self._prev_prev_rudder = self._prev_rudder
        self._prev_prev_sail = self._prev_sail
        self._prev_rudder = rudder_cmd
        self._prev_sail = sail_cmd
        self._prev_s_progress = err["s_progress"]

        if err["speed"] < 0.25:
            self._low_speed_steps += 1
        else:
            self._low_speed_steps = 0

        terminated = False
        ct_limit = (
            max(self.max_cross_track, self.VMG_MAX_CT_M)
            if self.reward_mode == "vmg"
            else self.max_cross_track
        )
        if self.terminate_on_off_track and err["cross_track"] > ct_limit:
            terminated = True
        if self.terminate_on_stall and self._low_speed_steps > 800:
            terminated = True
        truncated = bool(self._step_count >= self.max_steps)

        obs = self._obs_from_err(state, err, rudder_cmd, sail_cmd)
        n_cp = (
            int(self._checkpoint_tracker.checkpoints.shape[0])
            if self._checkpoint_tracker is not None
            else 0
        )
        if n_cp > 0:
            lap_progress = float(err["checkpoints_captured"] % n_cp) / float(n_cp)
        else:
            lap_progress = float(err["s_progress"] / perim)
        info = {
            "cross_track": err["cross_track"],
            "heading_err": err["heading_err"],
            "speed": err["speed"],
            "ds_forward": err["ds_forward"],
            "yaw_rate": err.get("yaw_rate", 0.0),
            "roll": err.get("roll", 0.0),
            "s_progress": err["s_progress"],
            "lap_progress": lap_progress,
            "path_perimeter_m": float(perim),
            "checkpoint_idx": int(err.get("checkpoint_idx", -1)),
            "checkpoints_captured": int(err.get("checkpoints_captured", 0)),
            "checkpoint_captured": bool(err.get("checkpoint_captured", False)),
            "episode_return": self._episode_return,
            "wind_strength": float(tw.strength),
            "wind_direction_deg": float(math.degrees(tw.direction)),
        }
        return obs, reward, terminated, truncated, info

    def _obs_from_err(
        self, state: np.ndarray, err: dict[str, float], rudder_cmd: float, sail_cmd: float
    ) -> np.ndarray:
        yaw = float(state[YAW])
        ref_h = err["ref_heading"]
        wind = sim_module.environment[TRUE_WIND]
        aw = calculate_apparent_wind(
            yaw, float(state[VEL_X]), float(state[VEL_Y]), wind, float(state[ROLL])
        )
        speed_norm = err["speed"] / max(HULL_SPEED, 0.5)
        perim = max(self._path_geom.perim, 1e-6)
        wd = float(wind.direction)
        # In VMG mode the first feature is SIGNED cross-track (which side of the line).
        ct_feat = (
            float(np.clip(float(err.get("signed_cross_track", 0.0)) / 25.0, -5.0, 5.0))
            if self.reward_mode == "vmg"
            else err["cross_track"] / 25.0
        )
        feats = [
            ct_feat,
            err["heading_err"] / math.pi,
            speed_norm,
            math.sin(yaw),
            math.cos(yaw),
            math.sin(ref_h),
            math.cos(ref_h),
            math.sin(float(aw.angle)),
            math.cos(float(aw.angle)),
            float(aw.speed) / max(float(wind.strength), 0.5),
            math.sin(wd),
            math.cos(wd),
            rudder_cmd / self.max_rudder,
            sail_cmd / self.max_sail,
            err["s_progress"] / perim,
            float(np.clip(float(state[YAW_RATE]) / 1.5, -5.0, 5.0)),
        ]
        if self.reward_mode == "vmg":
            cow = float(err.get("course_off_wind", 0.0))
            twa = float(err.get("twa", 0.0))
            feats.extend([math.sin(cow), math.cos(cow), math.sin(twa), math.cos(twa)])
        return np.array(feats, dtype=np.float32)

    def close(self):
        pass
