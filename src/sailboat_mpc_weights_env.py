"""
RL learns MPC cost weights (Q, R); ``mpc_linear_from_yaml.LinearMPCFromYAML`` executes control.

The high-level policy outputs normalized actions in [-1, 1]^5 mapped to log-scaled
``Q_pos``, ``Q_yaw``, ``Q_vel``, ``R_control``, and ``R_delta``. Those weights are held
fixed for ``weight_period`` seconds while the linear MPC solves at ``mpc_interval`` sim
steps (holding actuators between solves). Reward reuses the tiered path-following shaping
from :class:`SailboatGymEnv` (paper-style tracking + smoothness + tiered bonus/penalty).
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import numpy as np
from gymnasium import spaces

from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import mpc_forward_buffer_enabled, mpc_solve_args, run_py_path1_mpc
from sailboat_gym_env import SailboatGymEnv
import simulation as sim_module

# Bounds for each tunable MPC weight.
WEIGHT_BOUNDS = {
    "Q_pos": (10.0, 300.0),
    "Q_yaw": (5.0, 2000.0),
    "Q_vel": (0.0, 500.0),
    "R_control": (0.5, 200.0),
    "R_delta": (0.0, 5.0),
}
WEIGHT_KEYS = tuple(WEIGHT_BOUNDS.keys())

# ``run.py`` path-1 defaults via ``run_py_path1_mpc`` (waypoint ref, YAML Q/R).
_RUNPY_CFG = run_py_path1_mpc().cfg
RUNPY_DEFAULT_WEIGHTS = {k: float(getattr(_RUNPY_CFG, k)) for k in WEIGHT_KEYS}
RUNPY_CMD_SMOOTH_ALPHA = 0.01
RUNPY_SAIL_SAMPLE_TIME = 0.5


class SailboatMPCWeightsEnv(SailboatGymEnv):
    """Meta-RL env: policy tunes MPC Q/R; MPC drives rudder and sail."""

    def __init__(
        self,
        *,
        weight_period: float = 5.0,
        mpc_interval: int = 10,
        mpc_horizon: int = 50,
        reference_mode: str = "waypoint",
        run_py_fidelity: bool = False,
        use_predefined_sail: bool | None = None,
        **kwargs,
    ):
        # Schedule only when explicitly requested; otherwise share apparent-wind sail
        # across controllers (rudder/MPC-weights only). Pass sail_mode="free" to opt out.
        if use_predefined_sail is True:
            kwargs.setdefault("sail_mode", "schedule")
        elif run_py_fidelity or kwargs.get("match_run_py", False):
            kwargs.setdefault("sail_mode", "apparent_wind")
        kwargs.setdefault("tacking_guidance", False)
        kwargs.setdefault("tiered_reward", False)
        kwargs.setdefault("reward_mode", "track")
        kwargs.setdefault("objective", "path")
        super().__init__(**kwargs)

        self.run_py_fidelity = bool(run_py_fidelity)
        if self.run_py_fidelity:
            mpc_interval = 1
        self.use_predefined_sail = self.sail_mode == "schedule"
        self.weight_period = float(weight_period)
        self.mpc_interval = max(1, int(mpc_interval))
        self._substeps = max(1, int(round(self.weight_period / self.sample_time)))
        self._mpc_horizon = int(mpc_horizon)
        self._reference_mode = str(reference_mode).strip().lower()
        self._sim_step_count = 0
        self._decision_count = 0
        self._mpc_s_progress = 0.0
        self._mpc_use_forward_buffer = mpc_forward_buffer_enabled(bool(self._path_closed))
        self._cmd_smooth_alpha = RUNPY_CMD_SMOOTH_ALPHA if self.run_py_fidelity else 0.0
        self._applied_rudder = 0.0
        self._applied_sail = float(self.min_sail)
        self.max_steps = max(1, int(self.episode_seconds / self.weight_period))

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(WEIGHT_KEYS),), dtype=np.float32
        )
        self._obs_dim = 21  # base 16 + 5 normalized weight features
        self.observation_space = spaces.Box(
            low=-np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            high=np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )

        self._mpc: Optional[LinearMPCFromYAML] = None
        self._mpc_cfg = LinearMPCConfig(
            horizon=self._mpc_horizon,
            dt=self.sample_time,
            reference_mode=self._reference_mode,
            **RUNPY_DEFAULT_WEIGHTS,
            Q_act=float(_RUNPY_CFG.Q_act),
            W_no_go_zone=float(_RUNPY_CFG.W_no_go_zone),
        )
        self._w_norm = np.zeros(len(WEIGHT_KEYS), dtype=np.float32)
        self._hold_rudder = 0.0
        self._hold_sail = float(self.min_sail)

    @staticmethod
    def _log_map(a: float, lo: float, hi: float) -> float:
        t = float(np.clip((float(a) + 1.0) * 0.5, 0.0, 1.0))
        if hi <= lo:
            return lo
        if lo <= 0.0:
            return lo + t * (hi - lo)
        return float(10.0 ** (math.log10(lo) + t * (math.log10(hi) - math.log10(lo))))

    @staticmethod
    def _norm_weight(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        if lo > 0.0 and val > 0.0:
            lv = (math.log10(val) - math.log10(lo)) / (
                math.log10(hi) - math.log10(lo) + 1e-12
            )
            return float(np.clip(lv, 0.0, 1.0) * 2.0 - 1.0)
        return float(np.clip((val - lo) / (hi - lo + 1e-12), 0.0, 1.0) * 2.0 - 1.0)

    def _apply_weights(self, action: np.ndarray) -> None:
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        cfg = copy.copy(self._mpc_cfg)
        vals = []
        for i, key in enumerate(WEIGHT_KEYS):
            lo, hi = WEIGHT_BOUNDS[key]
            v = self._log_map(a[i], lo, hi)
            setattr(cfg, key, v)
            vals.append(v)
            self._w_norm[i] = self._norm_weight(v, lo, hi)
        self._mpc = LinearMPCFromYAML(cfg)

    def _set_default_weights(self) -> None:
        cfg = copy.copy(self._mpc_cfg)
        for i, key in enumerate(WEIGHT_KEYS):
            v = float(RUNPY_DEFAULT_WEIGHTS[key])
            setattr(cfg, key, v)
            lo, hi = WEIGHT_BOUNDS[key]
            self._w_norm[i] = self._norm_weight(v, lo, hi)
        self._mpc = LinearMPCFromYAML(cfg)

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        assert self._mpc is not None and self._traj_xy is not None
        px, py = float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        nwp, solve_kw, traj_mpc, s_buf = mpc_solve_args(
            self._mpc.cfg,
            self._path_geom,
            self._traj_xy,
            px,
            py,
            speed,
            path_closed=bool(self._path_closed),
            s_progress=float(self._mpc_s_progress),
            use_forward_buffer=self._mpc_use_forward_buffer,
        )
        rud, sail, ok, _ = self._mpc.solve(
            traj_mpc,
            nwp,
            sim_module.environment,
            self._integrator.t,
            use_warm_start=True,
            current_state=state,
            **solve_kw,
        )
        self._mpc_s_progress = float(s_buf)
        if ok:
            return (
                float(np.clip(rud, -self.max_rudder, self.max_rudder)),
                float(np.clip(sail, self.min_sail, self.max_sail)),
            )
        return self._hold_rudder, self._hold_sail

    def _apply_actuator_commands(
        self, rudder_cmd: float, sail_cmd: float, state: np.ndarray
    ) -> tuple[float, float]:
        """Low-pass + fixed sail mapping when ``sail_mode`` is not ``free``."""
        if self.sail_mode != "free":
            sail_cmd = self._resolve_sail_command(state, sail_cmd)
        if self._cmd_smooth_alpha > 0.0:
            alpha = self._cmd_smooth_alpha
            applied_rudder = alpha * self._applied_rudder + (1.0 - alpha) * float(rudder_cmd)
            applied_sail = alpha * self._applied_sail + (1.0 - alpha) * float(sail_cmd)
        else:
            applied_rudder = float(rudder_cmd)
            applied_sail = float(sail_cmd)
        if not self.run_py_fidelity:
            applied_rudder, applied_sail = self._finalize_commands(applied_rudder, applied_sail)
        else:
            applied_rudder = float(np.clip(applied_rudder, -self.max_rudder, self.max_rudder))
            applied_sail = float(np.clip(applied_sail, self.min_sail, self.max_sail))
        self._applied_rudder = applied_rudder
        self._applied_sail = applied_sail
        return applied_rudder, applied_sail

    def _obs_with_weights(
        self, state: np.ndarray, err: dict, rudder_cmd: float, sail_cmd: float
    ) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder_cmd, sail_cmd)
        return np.concatenate([base, self._w_norm.astype(np.float32)])

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._sim_step_count = 0
        self._decision_count = 0
        self._mpc_s_progress = 0.0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        self._set_default_weights()
        err = self._guidance_errors(self._integrator.y)
        obs = self._obs_with_weights(self._integrator.y, err, 0.0, self._hold_sail)
        info["mpc_weights"] = {k: float(getattr(self._mpc.cfg, k)) for k in WEIGHT_KEYS}
        return obs, info

    def step(self, action):
        assert self._integrator is not None
        self._apply_weights(action)
        self._decision_count += 1

        reward_sum = 0.0
        err = self._guidance_errors(self._integrator.y)
        terminated = False
        truncated = False

        for sub in range(self._substeps):
            self._maybe_shift_wind()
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
            reward_sum += r
            self._episode_return += r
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
        obs = self._obs_with_weights(
            self._integrator.y, err, self._applied_rudder, self._applied_sail
        )
        tw = sim_module.environment[sim_module.TRUE_WIND]
        perim = max(self._path_geom.perim, 1e-6)
        info = {
            "cross_track": err["cross_track"],
            "heading_err": err["heading_err"],
            "speed": err["speed"],
            "ds_forward": err["ds_forward"],
            "lap_progress": float(err["s_progress"] / perim),
            "episode_return": self._episode_return,
            "mpc_weights": {k: float(getattr(self._mpc.cfg, k)) for k in WEIGHT_KEYS},
            "wind_direction_deg": float(math.degrees(tw.direction)),
        }
        return obs, float(reward_sum), terminated, truncated, info
