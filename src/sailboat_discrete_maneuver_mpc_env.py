"""Discrete tack/jibe mode selector + MPC tracker.

RL chooses one of five modes every ``plan_period`` seconds; linear MPC tracks a
short local polyline built for that mode:

  0 FOLLOW     – zero-offset path waypoints (reference track)
  1 TACK_PORT  – close-hauled port  (wind_from + 45°)
  2 TACK_STBD  – close-hauled starboard (wind_from − 45°)
  3 JIBE_PORT  – broad-reach / jibe port (wind_from + 135°)
  4 JIBE_STBD  – broad-reach / jibe starboard (wind_from − 135°)

Sail uses schedule (or apparent-wind) — not from RL.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from path_guidance import wrap_pi
from sailboat_gym_env import HULL_SPEED, SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS
from sailboat_rl_planner_mpc_env import build_offset_waypoints

_RUNPY_CFG = run_py_path1_mpc().cfg
NOGO_HALF = math.radians(45.0)

MODE_FOLLOW = 0
MODE_TACK_PORT = 1
MODE_TACK_STBD = 2
MODE_JIBE_PORT = 3
MODE_JIBE_STBD = 4
N_MODES = 5
MODE_NAMES = ("FOLLOW", "TACK_PORT", "TACK_STBD", "JIBE_PORT", "JIBE_STBD")


def build_heading_waypoints(
    px: float, py: float, heading: float, *, n: int, ds: float
) -> np.ndarray:
    """Open polyline from (px, py) along ``heading`` (n+1 points, spacing ds)."""
    n = max(1, int(n))
    pts = np.zeros((n + 1, 2), dtype=float)
    pts[0, 0], pts[0, 1] = float(px), float(py)
    c, s = math.cos(heading), math.sin(heading)
    for i in range(n):
        d = float(ds) * float(i + 1)
        pts[i + 1, 0] = px + d * c
        pts[i + 1, 1] = py + d * s
    return pts


def mode_heading(wind_from: float, mode: int) -> Optional[float]:
    """Return commanded heading for maneuver modes; None for FOLLOW."""
    m = int(mode)
    if m == MODE_TACK_PORT:
        return wrap_pi(wind_from + NOGO_HALF)
    if m == MODE_TACK_STBD:
        return wrap_pi(wind_from - NOGO_HALF)
    if m == MODE_JIBE_PORT:
        return wrap_pi(wind_from + (math.pi - NOGO_HALF))
    if m == MODE_JIBE_STBD:
        return wrap_pi(wind_from - (math.pi - NOGO_HALF))
    return None


class SailboatDiscreteManeuverMPCEnv(SailboatGymEnv):
    """RL selects discrete sail mode; MPC executes the corresponding local path."""

    def __init__(
        self,
        *,
        plan_period: float = 5.0,
        n_waypoints: int = 4,
        waypoint_spacing_m: float = 25.0,
        mpc_horizon: int = 50,
        run_py_fidelity: bool = True,
        use_predefined_sail: bool = True,
        w_progress: float = 1.0,
        w_cte: float = 0.04,
        w_vmg: float = 0.6,
        w_switch: float = 0.5,
        w_nogo: float = 0.4,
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
        self.w_progress = float(w_progress)
        self.w_cte = float(w_cte)
        self.w_vmg = float(w_vmg)
        self.w_switch = float(w_switch)
        self.w_nogo = float(w_nogo)
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        self.action_space = spaces.Discrete(N_MODES)
        # base 16 + one-hot mode (5) + upwind + mode_id_norm
        self._obs_dim = 16 + N_MODES + 2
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
        self._mode = MODE_FOLLOW
        self._prev_mode = MODE_FOLLOW
        self._planned_traj: Optional[np.ndarray] = None
        self._cmd_heading: Optional[float] = None
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._mode_path: list[dict] = []
        self._seg_xs: list[float] = []
        self._seg_ys: list[float] = []
        self._seg_mode = MODE_FOLLOW
        self._n_switches = 0

    def _wind_from(self) -> float:
        tw = sim_module.environment[sim_module.TRUE_WIND]
        return float(tw.direction) + math.pi

    def _upwind_alpha(self, ref_heading: float) -> float:
        wind_from = self._wind_from()
        course_off = abs(wrap_pi(ref_heading - wind_from))
        return float(np.clip((NOGO_HALF - course_off) / NOGO_HALF, 0.0, 1.0))

    def _parse_mode(self, action) -> int:
        a = np.asarray(action).reshape(-1)
        return int(np.clip(int(a[0]), 0, N_MODES - 1))

    def _update_plan(self, mode: int, state: np.ndarray) -> None:
        assert self._path_geom is not None
        self._prev_mode = int(self._mode)
        self._mode = int(mode)
        if self._mode != self._prev_mode:
            self._n_switches += 1

        s0 = float(self._path_s_progress)
        if self._mode == MODE_FOLLOW:
            zeros = np.zeros(self.n_waypoints, dtype=np.float32)
            self._planned_traj = build_offset_waypoints(
                self._path_geom,
                s0,
                zeros,
                ds=self.waypoint_spacing_m,
                max_lat_m=1.0,
            )
            self._cmd_heading = None
            return

        heading = mode_heading(self._wind_from(), self._mode)
        assert heading is not None
        self._cmd_heading = float(heading)
        px = float(state[sim_module.POS_X])
        py = float(state[sim_module.POS_Y])
        self._planned_traj = build_heading_waypoints(
            px,
            py,
            heading,
            n=self.n_waypoints,
            ds=self.waypoint_spacing_m,
        )

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._planned_traj is None or self._planned_traj.shape[0] < 2:
            return self._hold_rudder, self._hold_sail
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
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

    def _mode_one_hot(self, mode: int) -> np.ndarray:
        oh = np.zeros(N_MODES, dtype=np.float32)
        oh[int(mode)] = 1.0
        return oh

    def _obs_full(self, state, err, rudder, sail) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder, sail)
        upwind = self._upwind_alpha(float(err["ref_heading"]))
        return np.concatenate(
            [
                base,
                self._mode_one_hot(self._mode),
                np.array(
                    [upwind, float(self._mode) / float(N_MODES - 1)],
                    dtype=np.float32,
                ),
            ]
        )

    def _flush_mode_segment(self) -> None:
        if not self._seg_xs:
            return
        self._mode_path.append(
            {
                "mode": int(self._seg_mode),
                "mode_name": MODE_NAMES[int(self._seg_mode)],
                "xs": list(self._seg_xs),
                "ys": list(self._seg_ys),
            }
        )
        self._seg_xs = []
        self._seg_ys = []

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        self._mode = MODE_FOLLOW
        self._prev_mode = MODE_FOLLOW
        self._n_switches = 0
        self._mode_path = []
        self._seg_xs = []
        self._seg_ys = []
        self._seg_mode = MODE_FOLLOW
        st = self._integrator.y
        self._update_plan(MODE_FOLLOW, st)
        # reset() should not count the initial FOLLOW as a switch
        self._n_switches = 0
        self._prev_mode = MODE_FOLLOW
        err = self._guidance_errors(st)
        obs = self._obs_full(st, err, 0.0, self._hold_sail)
        info["mode"] = MODE_FOLLOW
        info["mode_name"] = MODE_NAMES[MODE_FOLLOW]
        info["n_switches"] = 0
        return obs, info

    def step(self, action):
        assert self._integrator is not None
        mode = self._parse_mode(action)
        # Close previous colored segment if mode changes mid-episode.
        if mode != self._seg_mode and self._seg_xs:
            self._flush_mode_segment()
            self._seg_mode = mode

        self._update_plan(mode, self._integrator.y)
        self._decision_count += 1
        switched = int(self._mode != self._prev_mode)

        reward_sum = 0.0
        err = self._guidance_errors(self._integrator.y)
        terminated = False
        truncated = False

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
            self._seg_xs.append(float(st[sim_module.POS_X]))
            self._seg_ys.append(float(st[sim_module.POS_Y]))

            # Progress / tracking core, reweighted for maneuver learning.
            ds = float(err["ds_forward"])
            ct = float(err["cross_track"])
            speed = float(err["speed"])
            upwind = self._upwind_alpha(float(err["ref_heading"]))
            vmg = min(speed, HULL_SPEED) * math.cos(float(err["heading_err"]))

            r = self.w_progress * ds
            # Soft CTE always; weaker when deliberately off-path on a tack/jibe.
            cte_scale = 1.0 if self._mode == MODE_FOLLOW else 0.35
            r -= self.w_cte * cte_scale * ct
            r += self.w_vmg * upwind * max(vmg, 0.0)
            r += 0.05 * min(speed, HULL_SPEED)

            tw = sim_module.environment[sim_module.TRUE_WIND]
            twa = wrap_pi(float(st[sim_module.YAW]) - (float(tw.direction) + math.pi))
            if abs(twa) < NOGO_HALF:
                r -= self.w_nogo * (NOGO_HALF - abs(twa))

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

        # Charge switch cost once per decision (not per substep).
        reward_sum -= self.w_switch * float(switched)
        self._episode_return -= self.w_switch * float(switched)

        truncated = truncated or bool(self._decision_count >= self.max_steps)
        if terminated or truncated:
            self._flush_mode_segment()

        obs = self._obs_full(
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
            "mode": int(self._mode),
            "mode_name": MODE_NAMES[int(self._mode)],
            "cmd_heading": self._cmd_heading,
            "n_switches": int(self._n_switches),
            "mode_paths": list(self._mode_path),
            "wind_direction_deg": float(math.degrees(tw.direction)),
            "upwind_alpha": self._upwind_alpha(float(err["ref_heading"])),
        }
        return obs, float(reward_sum), terminated, truncated, info
