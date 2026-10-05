"""RL selects the next 3 global checkpoints; classical spline + MPC execute.

Architecture:
  Global (fixed 10–50 m gates)
    → RL picks 3 upcoming checkpoints from a window (env-conditioned)
    → local spline through those gates → 10-pt (x,y,yaw,vx,r)
    → LinearMPC tracks (xy waypoint mode by default)

Ablation action ``sequential`` = first 3 gates in the window (default mission).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from global_checkpoint_plan import global_checkpoints, nearest_checkpoint_index
from local_spline_planner import plan_local_through_selected
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from path_guidance import wrap_pi
from sailboat_gym_env import HULL_SPEED, SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS

_RUNPY_CFG = run_py_path1_mpc().cfg
NOGO_HALF = math.radians(45.0)


class SailboatRLCheckpointSelectEnv(SailboatGymEnv):
    """Policy outputs 3 checkpoint choices; spline+MPC track them."""

    def __init__(
        self,
        *,
        spacing_m: float = 25.0,
        candidate_window: int = 8,
        n_select: int = 3,
        n_local_points: int = 10,
        plan_period: float = 5.0,
        mpc_horizon: int = 50,
        xy_only_ref: bool = True,
        w_skip: float = 0.02,
        w_vmg: float = 0.4,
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
        self.candidate_window = max(int(n_select), int(candidate_window))
        self.n_select = max(1, int(n_select))
        self.n_local_points = max(2, int(n_local_points))
        self.plan_period = float(plan_period)
        self.xy_only_ref = bool(xy_only_ref)
        self.w_skip = float(w_skip)
        self.w_vmg = float(w_vmg)
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        # Continuous ranks in [-1, 1]^n_select → indices into upcoming window.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_select,), dtype=np.float32
        )
        # base 16 + window*(dist, bearing, ds) + selected ranks + upwind
        self._obs_dim = 16 + self.candidate_window * 3 + self.n_select + 1
        self.observation_space = spaces.Box(
            low=-np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            high=np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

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
        self._selected_idx: np.ndarray = np.zeros(self.n_select, dtype=int)
        self._action_ranks: np.ndarray = np.linspace(-1.0, 1.0, self.n_select, dtype=np.float32)
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._cand_start = 0

    def _ensure_global(self) -> None:
        assert self._path_geom is not None
        self._checkpoints = global_checkpoints(
            self._path_geom, spacing_m=self.spacing_m, include_start=True
        )

    def _candidate_slice(self) -> tuple[int, np.ndarray]:
        assert self._checkpoints is not None
        i0 = nearest_checkpoint_index(
            self._checkpoints, float(self._path_s_progress), ahead=True
        )
        i1 = min(len(self._checkpoints), i0 + self.candidate_window)
        # If near end, back up so window is full when possible.
        if i1 - i0 < self.candidate_window:
            i0 = max(0, i1 - self.candidate_window)
        return i0, self._checkpoints[i0:i1]

    def _ranks_to_indices(self, action: np.ndarray, n_cand: int) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if a.size < self.n_select:
            a = np.pad(a, (0, self.n_select - a.size))
        a = a[: self.n_select]
        self._action_ranks = a.astype(np.float32)
        # Map each rank to [0, n_cand-1], then enforce strictly increasing when possible.
        raw = np.floor((a + 1.0) * 0.5 * max(n_cand - 1, 0) + 1e-9).astype(int)
        raw = np.clip(raw, 0, max(n_cand - 1, 0))
        chosen = []
        last = -1
        for r in raw:
            r = int(max(r, last + 1)) if last >= 0 else int(r)
            if r > n_cand - 1:
                r = n_cand - 1
            # If collision at end, keep last index (degenerate short plan).
            if chosen and r <= chosen[-1]:
                r = min(n_cand - 1, chosen[-1] + 1) if chosen[-1] + 1 < n_cand else chosen[-1]
            chosen.append(r)
            last = r
        # Ensure length n_select
        while len(chosen) < self.n_select:
            chosen.append(min(n_cand - 1, chosen[-1] + 1) if chosen else 0)
        return np.asarray(chosen[: self.n_select], dtype=int)

    @staticmethod
    def sequential_action(n_select: int = 3) -> np.ndarray:
        """Action that selects the first ``n_select`` candidates (default mission)."""
        if n_select <= 1:
            return np.array([-1.0], dtype=np.float32)
        # ranks that map to indices 0,1,2,... under our floor mapping for large windows.
        # For window W, index k ≈ ((a+1)/2)*(W-1) => a = 2*k/(W-1)-1.
        # sequential_action is window-agnostic: use evenly spaced low ranks; env enforces 0..n-1.
        return np.linspace(-1.0, -1.0 + 2.0 * (n_select - 1) / max(n_select + 4, 1), n_select).astype(
            np.float32
        )

    def _update_plan_from_action(self, action: np.ndarray, state: np.ndarray) -> None:
        assert self._checkpoints is not None and self._path_geom is not None
        self._cand_start, cands = self._candidate_slice()
        n_cand = max(1, len(cands))
        local = self._ranks_to_indices(action, n_cand)
        self._selected_idx = local
        sel_xy = cands[local, :2]
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        self._local_traj = plan_local_through_selected(
            self._path_geom,
            sel_xy,
            s_progress=float(self._path_s_progress),
            speed=max(0.5, speed),
            n_points=self.n_local_points,
            boat_xy=(float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])),
        )

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._local_traj is None:
            return self._hold_rudder, self._hold_sail
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        if self.xy_only_ref:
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

    def _upwind_alpha(self, ref_heading: float) -> float:
        tw = sim_module.environment[sim_module.TRUE_WIND]
        wind_from = float(tw.direction) + math.pi
        course_off = abs(wrap_pi(ref_heading - wind_from))
        return float(np.clip((NOGO_HALF - course_off) / NOGO_HALF, 0.0, 1.0))

    def _candidate_features(self, state: np.ndarray) -> np.ndarray:
        px, py = float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])
        yaw = float(state[sim_module.YAW])
        _, cands = self._candidate_slice()
        feats = np.zeros(self.candidate_window * 3, dtype=np.float32)
        for i in range(self.candidate_window):
            if i >= len(cands):
                break
            cx, cy, s_cp = float(cands[i, 0]), float(cands[i, 1]), float(cands[i, 2])
            dx, dy = cx - px, cy - py
            dist = math.hypot(dx, dy)
            bearing = wrap_pi(math.atan2(dy, dx) - yaw)
            s_to = max(0.0, s_cp - float(self._path_s_progress))
            feats[3 * i : 3 * i + 3] = (dist / 100.0, bearing / math.pi, s_to / 100.0)
        return feats

    def _obs_full(self, state, err, rudder, sail) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder, sail)
        upwind = self._upwind_alpha(float(err["ref_heading"]))
        return np.concatenate(
            [
                base,
                self._candidate_features(state),
                self._action_ranks.astype(np.float32),
                np.array([upwind], dtype=np.float32),
            ]
        )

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
        # Start on sequential next-3 (stable bootstrap).
        seq = np.linspace(-1.0, -0.5, self.n_select).astype(np.float32)
        self._update_plan_from_action(seq, st)
        err = self._guidance_errors(st)
        obs = self._obs_full(st, err, 0.0, self._hold_sail)
        info.update(self._plan_info())
        return obs, info

    def _plan_info(self) -> dict:
        abs_idx = (self._cand_start + self._selected_idx).tolist()
        return {
            "n_checkpoints": int(len(self._checkpoints)) if self._checkpoints is not None else 0,
            "candidate_start": int(self._cand_start),
            "selected_local": self._selected_idx.tolist(),
            "selected_global": abs_idx,
            "action_ranks": self._action_ranks.copy(),
            "local_traj": None if self._local_traj is None else self._local_traj.copy(),
            "spacing_m": self.spacing_m,
        }

    def step(self, action):
        assert self._integrator is not None
        self._update_plan_from_action(action, self._integrator.y)
        self._decision_count += 1

        # Mild skip penalty: prefer nearer first gate (index 0) unless useful.
        skip_pen = self.w_skip * float(np.mean(self._selected_idx))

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
            upwind = self._upwind_alpha(float(err["ref_heading"]))
            vmg = min(float(err["speed"]), HULL_SPEED) * math.cos(float(err["heading_err"]))
            r += self.w_vmg * upwind * max(vmg, 0.0)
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

        reward_sum -= skip_pen
        self._episode_return -= skip_pen
        truncated = truncated or bool(self._decision_count >= self.max_steps)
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
            "xs": xs,
            "ys": ys,
            "wind_direction_deg": float(math.degrees(tw.direction)),
            **self._plan_info(),
        }
        return obs, float(reward_sum), terminated, truncated, info
