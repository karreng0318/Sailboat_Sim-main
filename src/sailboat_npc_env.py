"""Neural predictive control env: MPC-aligned obs + short-horizon predictive cost.

Policy learns rudder only; sail is ``apparent_wind``. After each plant step we
open-loop-unroll the nonlinear ODE for ``pred_horizon`` steps with the held
rudder command and add a discounted MPC-style stage cost to the PPO reward.
"""

from __future__ import annotations

import math

import numpy as np

import simulation as sim_module
from path_guidance import (
    project_point_on_polyline_geom,
    point_at_arc_length_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from sail_control import sail_from_apparent_wind
from sailboat_gym_env import POS_X, POS_Y, VEL_X, VEL_Y, YAW, _deq_sparse
from sailboat_mpc_aligned_env import SailboatMPCAlignedEnv
from simulation import RUDDER_ANGLE, SAIL_ANGLE


def open_loop_predictive_cost(
    *,
    state0: np.ndarray,
    rudder_cmd: float,
    path_geom,
    horizon: int,
    dt: float,
    w_ct: float,
    w_yaw: float,
    w_prog: float,
    min_sail: float,
    max_sail: float,
    max_rudder: float,
    rudder_slew: float,
    sail_slew: float,
    prev_rudder: float,
    prev_sail: float,
    euler_max_dt: float = 0.01,
) -> float:
    """Mean stage cost of holding ``rudder_cmd`` for ``horizon`` Euler steps.

    Mutates ``sim_module.environment`` rudder/sail temporarily, then restores.
    Wind / waves are left frozen (short-horizon approximation).
    """
    if horizon <= 0:
        return 0.0

    rudder_saved = sim_module.environment[RUDDER_ANGLE]
    sail_saved = sim_module.environment[SAIL_ANGLE]

    y = np.asarray(state0, dtype=float).copy()
    rudder = float(prev_rudder)
    sail = float(prev_sail)
    t = 0.0
    total = 0.0
    s_prev = float(project_point_on_polyline_geom(path_geom, float(y[POS_X]), float(y[POS_Y]))[0])

    try:
        for _ in range(int(horizon)):
            # Slew toward held rudder; sail from apparent wind (plant-consistent).
            rudder = rudder + float(
                np.clip(rudder_cmd - rudder, -rudder_slew, rudder_slew)
            )
            rudder = float(np.clip(rudder, -max_rudder, max_rudder))
            sail_tgt = sail_from_apparent_wind(y, min_sail=min_sail, max_sail=max_sail)
            sail = sail + float(np.clip(sail_tgt - sail, -sail_slew, sail_slew))
            sail = float(np.clip(sail, min_sail, max_sail))

            sim_module.environment[RUDDER_ANGLE] = rudder
            sim_module.environment[SAIL_ANGLE] = sail

            # Match _EulerIntegrator sub-stepping.
            end_t = t + dt
            while end_t - t > 1.1 * euler_max_dt:
                y = y + _deq_sparse(t, y) * euler_max_dt
                t += euler_max_dt
            y = y + _deq_sparse(t, y) * (end_t - t)
            t = end_t

            px, py = float(y[POS_X]), float(y[POS_Y])
            yaw = float(y[YAW])
            s_near, _, _ = project_point_on_polyline_geom(path_geom, px, py)
            nx, ny, _ = point_at_arc_length_geom(path_geom, s_near)
            ct = math.hypot(px - nx, py - ny)
            ref_h = tangent_heading_at_arc_length_geom(path_geom, s_near)
            he = wrap_pi(ref_h - yaw)
            ds = float(s_near - s_prev)
            # Bound progress credit (closed-loop seam / projection noise).
            speed = math.hypot(float(y[VEL_X]), float(y[VEL_Y]))
            ds = float(np.clip(ds, -0.5, max(0.5, speed * dt * 2.0)))
            s_prev = float(s_near)

            total += w_ct * ct * ct + w_yaw * he * he - w_prog * ds
    finally:
        sim_module.environment[RUDDER_ANGLE] = rudder_saved
        sim_module.environment[SAIL_ANGLE] = sail_saved

    return float(total / float(horizon))


class SailboatNPCEnv(SailboatMPCAlignedEnv):
    """MPC-aligned plant with short-horizon predictive cost in the reward."""

    def __init__(
        self,
        *,
        pred_horizon: int = 25,
        pred_weight: float = 0.05,
        w_ct: float = 1.0,
        w_yaw: float = 8.0,
        w_prog: float = 2.0,
        pred_every: int = 1,
        **kwargs,
    ):
        kwargs.setdefault("sail_mode", "apparent_wind")
        kwargs.setdefault("match_run_py", True)
        kwargs.setdefault("reward_mode", "track")
        kwargs.setdefault("tacking_guidance", False)
        kwargs.setdefault("tiered_reward", False)
        kwargs.setdefault("reference_progress_mode", "instant")
        super().__init__(**kwargs)
        self.pred_horizon = max(0, int(pred_horizon))
        self.pred_weight = float(pred_weight)
        self.w_ct = float(w_ct)
        self.w_yaw = float(w_yaw)
        self.w_prog = float(w_prog)
        self.pred_every = max(1, int(pred_every))
        self._pred_calls = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        if (
            self.pred_horizon > 0
            and self.pred_weight > 0.0
            and self._path_geom is not None
            and (self._step_count % self.pred_every) == 0
        ):
            # Receding-horizon cost of holding the command just applied.
            rudder_cmd = float(self._prev_rudder)
            sail_cmd = float(self._prev_sail)
            pred = open_loop_predictive_cost(
                state0=np.asarray(self._integrator.y, dtype=float),
                rudder_cmd=rudder_cmd,
                path_geom=self._path_geom,
                horizon=self.pred_horizon,
                dt=self.sample_time,
                w_ct=self.w_ct,
                w_yaw=self.w_yaw,
                w_prog=self.w_prog,
                min_sail=self.min_sail,
                max_sail=self.max_sail,
                max_rudder=self.max_rudder,
                rudder_slew=self.max_rudder_slew if self.enforce_slew_limits else 1e9,
                sail_slew=self.max_sail_slew if self.enforce_slew_limits else 1e9,
                prev_rudder=rudder_cmd,
                prev_sail=sail_cmd,
            )
            reward = float(reward) - self.pred_weight * pred
            info = dict(info)
            info["pred_cost"] = pred
            info["reward_with_pred"] = reward
            self._pred_calls += 1
            # Parent already accumulated the unshaped reward; add the predictive term.
            self._episode_return += -self.pred_weight * pred
            info["episode_return"] = self._episode_return

        return obs, reward, terminated, truncated, info
