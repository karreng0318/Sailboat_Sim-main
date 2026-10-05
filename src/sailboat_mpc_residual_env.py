"""MPC base controller + learned residual corrections on rudder/sail."""

from __future__ import annotations

import math

import numpy as np

from gymnasium import spaces

from mpc_rl_alignment import mpc_solve_args, run_py_path1_mpc
from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv
import simulation as sim_module
from simulation import POS_X, POS_Y, VEL_X, VEL_Y


class SailboatMPCResidualEnv(SailboatMPCAlignedEnv):
    """
    Low-level MPC (``run_py_path1_mpc``) executes each step; the RL policy outputs
    bounded residuals added on top:

    ``u = u_mpc + action * residual_scale``, clipped to actuator limits.

    Observations match :class:`SailboatMPCAlignedEnv` but encode **MPC base**
    rudder/sail (not the residual-applied command) so the policy learns corrections
    relative to the expert.
    """

    def __init__(
        self,
        *,
        residual_rudder_rad: float = 0.35,
        residual_sail_rad: float = 0.25,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._mpc = run_py_path1_mpc()
        self._residual_rudder = float(residual_rudder_rad)
        self._residual_sail = float(residual_sail_rad)
        self._mpc_hold_rudder = 0.0
        self._mpc_hold_sail = float(self._prev_sail)
        if self.sail_mode != "free":
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def _mpc_base_commands(self, state: np.ndarray) -> tuple[float, float]:
        assert self._traj_xy is not None and self._path_geom is not None
        px, py = float(state[POS_X]), float(state[POS_Y])
        spd = math.hypot(float(state[VEL_X]), float(state[VEL_Y]))
        nwp, solve_kw, traj_mpc, _ = mpc_solve_args(
            self._mpc.cfg,
            self._path_geom,
            self._traj_xy,
            px,
            py,
            spd,
            path_closed=bool(self._path_closed),
            s_progress=float(self._path_s_progress),
        )
        rud, sail, ok, _ = self._mpc.solve(
            traj_mpc,
            nwp,
            sim_module.environment,
            float(self._integrator.t),
            use_warm_start=True,
            current_state=state,
            **solve_kw,
        )
        if not ok:
            rud, sail = self._mpc_hold_rudder, self._mpc_hold_sail
        else:
            rud = float(np.clip(rud, -self.max_rudder, self.max_rudder))
            sail = float(np.clip(sail, self.min_sail, self.max_sail))
            self._mpc_hold_rudder, self._mpc_hold_sail = rud, sail
        return rud, sail

    def _residual_to_commands(
        self, action: np.ndarray, state: np.ndarray
    ) -> tuple[float, float, float, float]:
        mpc_rud, mpc_sail = self._mpc_base_commands(state)
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        rudder_cmd = float(
            np.clip(
                mpc_rud + float(a[0]) * self._residual_rudder,
                -self.max_rudder,
                self.max_rudder,
            )
        )
        if self.sail_mode == "free":
            sail_cmd = float(
                np.clip(
                    mpc_sail + float(a[1]) * self._residual_sail,
                    self.min_sail,
                    self.max_sail,
                )
            )
        else:
            sail_cmd = self._resolve_sail_command(state, mpc_sail)
        return mpc_rud, mpc_sail, rudder_cmd, sail_cmd

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._mpc_hold_rudder = 0.0
        self._mpc_hold_sail = float(self._prev_sail)
        st = self._integrator.y
        mpc_rud, mpc_sail = self._mpc_base_commands(st)
        err = self._guidance_errors(st, advance_checkpoint=False)
        obs = self._obs_from_err(st, err, mpc_rud, mpc_sail)
        info["mpc_rudder"] = mpc_rud
        info["mpc_sail"] = mpc_sail
        return obs, info

    def step(self, action):
        assert self._integrator is not None
        if not self.match_run_py:
            self._maybe_shift_wind()
        self._apply_gusts()

        state_pre = self._integrator.y
        mpc_rud, mpc_sail, rudder_cmd, sail_cmd = self._residual_to_commands(
            action, state_pre
        )
        rudder_cmd, sail_cmd = self._finalize_commands(rudder_cmd, sail_cmd)
        sim_module.environment[sim_module.RUDDER_ANGLE] = rudder_cmd
        sim_module.environment[sim_module.SAIL_ANGLE] = sail_cmd

        self._integrator.integrate(self._integrator.t + self.sample_time)
        state = self._integrator.y
        self._step_count += 1

        tw = sim_module.environment[sim_module.TRUE_WIND]
        perim = max(self._path_geom.perim, 1e-6)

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
        if self.terminate_on_off_track and err["cross_track"] > self.max_cross_track:
            terminated = True
        if self.terminate_on_stall and self._low_speed_steps > 800:
            terminated = True
        truncated = bool(self._step_count >= self.max_steps)

        obs = self._obs_from_err(state, err, mpc_rud, mpc_sail)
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
            "episode_return": self._episode_return,
            "wind_strength": float(tw.strength),
            "wind_direction_deg": float(math.degrees(tw.direction)),
            "mpc_rudder": mpc_rud,
            "mpc_sail": mpc_sail,
            "residual_rudder": rudder_cmd - mpc_rud,
            "residual_sail": sail_cmd - mpc_sail,
        }
        return obs, reward, terminated, truncated, info
