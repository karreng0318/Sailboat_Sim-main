"""Checkpoint-split RL path planner + MPC tracker.

The global path is divided into ``n_checkpoints`` arc-length gates. The policy
replans a short laterally-offset polyline toward the *current* gate; linear MPC
tracks it. Reward emphasizes gate approach / capture and VMG when the leg is
upwind (so tacking can emerge), with a soft global CTE term.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from path_guidance import (
    point_at_arc_length_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from sailboat_gym_env import HULL_SPEED, SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS
from sailboat_rl_planner_mpc_env import build_offset_waypoints

_RUNPY_CFG = run_py_path1_mpc().cfg
NOGO_HALF = math.radians(45.0)


def checkpoints_along_path(geom, n: int) -> np.ndarray:
    """Evenly spaced (x, y, s) checkpoints from near-start to end of path."""
    n = max(2, int(n))
    perim = max(float(geom.perim), 1e-6)
    ss = np.linspace(perim / n, perim, n, endpoint=True)
    out = np.zeros((n, 3), dtype=float)
    for i, s in enumerate(ss):
        x, y, _ = point_at_arc_length_geom(geom, float(s))
        out[i] = (x, y, float(s))
    return out


class SailboatCheckpointPlannerMPCEnv(SailboatGymEnv):
    """RL plans toward sequential path checkpoints; MPC executes."""

    def __init__(
        self,
        *,
        n_checkpoints: int = 6,
        capture_m: float = 30.0,
        plan_period: float = 5.0,
        n_waypoints: int = 4,
        waypoint_spacing_m: float = 20.0,
        max_lat_offset_m: float = 50.0,
        mpc_horizon: int = 50,
        run_py_fidelity: bool = True,
        use_predefined_sail: bool = True,
        w_capture: float = 25.0,
        w_approach: float = 0.15,
        w_vmg: float = 0.8,
        w_cte: float = 0.02,
        w_plan: float = 0.01,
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
        self.n_checkpoints = max(2, int(n_checkpoints))
        self.capture_m = float(capture_m)
        self.plan_period = float(plan_period)
        self.n_waypoints = max(2, int(n_waypoints))
        self.waypoint_spacing_m = float(waypoint_spacing_m)
        self.max_lat_offset_m = float(max_lat_offset_m)
        self.w_capture = float(w_capture)
        self.w_approach = float(w_approach)
        self.w_vmg = float(w_vmg)
        self.w_cte = float(w_cte)
        self.w_plan = float(w_plan)
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_waypoints,), dtype=np.float32
        )
        self._obs_dim = 16 + self.n_waypoints + 1 + 5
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
        self._checkpoints: Optional[np.ndarray] = None
        self._cp_idx = 0
        self._captures = 0
        self._dist_cp_prev = 0.0
        self._plan_norm = np.zeros(self.n_waypoints, dtype=np.float32)
        self._planned_traj: Optional[np.ndarray] = None
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._segment_stats: list[dict] = []
        self._seg_t0 = 0.0
        self._seg_ct: list[float] = []
        self._seg_xs: list[float] = []
        self._seg_ys: list[float] = []
        self._all_seg_paths: list[dict] = []

    def _ensure_checkpoints(self) -> None:
        assert self._path_geom is not None
        self._checkpoints = checkpoints_along_path(self._path_geom, self.n_checkpoints)

    def _cp_xy_s(self) -> tuple[float, float, float]:
        assert self._checkpoints is not None
        i = min(self._cp_idx, len(self._checkpoints) - 1)
        x, y, s = self._checkpoints[i]
        return float(x), float(y), float(s)

    def _upwind_alpha(self, ref_heading: float) -> float:
        tw = sim_module.environment[sim_module.TRUE_WIND]
        wind_from = float(tw.direction) + math.pi
        course_off = abs(wrap_pi(ref_heading - wind_from))
        return float(np.clip((NOGO_HALF - course_off) / NOGO_HALF, 0.0, 1.0))

    def _update_plan(self, action: np.ndarray) -> None:
        assert self._path_geom is not None and self._checkpoints is not None
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if a.size < self.n_waypoints:
            a = np.pad(a, (0, self.n_waypoints - a.size))
        a = a[: self.n_waypoints]
        self._plan_norm = a.astype(np.float32)
        s0 = float(self._path_s_progress)
        _, _, s_cp = self._cp_xy_s()
        s_cap = max(s0 + self.waypoint_spacing_m, s_cp)
        span = max(s_cap - s0, self.waypoint_spacing_m)
        ds = min(self.waypoint_spacing_m, span / float(self.n_waypoints))
        self._planned_traj = build_offset_waypoints(
            self._path_geom,
            s0,
            a,
            ds=ds,
            max_lat_m=self.max_lat_offset_m,
        )
        cx, cy, _ = self._cp_xy_s()
        self._planned_traj[-1, 0] = 0.5 * self._planned_traj[-1, 0] + 0.5 * cx
        self._planned_traj[-1, 1] = 0.5 * self._planned_traj[-1, 1] + 0.5 * cy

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

    def _checkpoint_features(self, state: np.ndarray) -> tuple[dict, np.ndarray]:
        px, py = float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])
        yaw = float(state[sim_module.YAW])
        cx, cy, s_cp = self._cp_xy_s()
        dx, dy = cx - px, cy - py
        dist = math.hypot(dx, dy)
        bearing = wrap_pi(math.atan2(dy, dx) - yaw)
        s_to = max(0.0, s_cp - float(self._path_s_progress))
        th = tangent_heading_at_arc_length_geom(
            self._path_geom, float(self._path_s_progress)
        )
        upwind = self._upwind_alpha(th)
        feats = np.array(
            [
                self._cp_idx / max(self.n_checkpoints - 1, 1),
                dist / 100.0,
                bearing / math.pi,
                s_to / 100.0,
                upwind,
            ],
            dtype=np.float32,
        )
        info = dict(
            dist_to_checkpoint=dist,
            bearing_to_checkpoint=bearing,
            s_to_checkpoint=s_to,
            checkpoint_idx=int(self._cp_idx),
            upwind_alpha=upwind,
            checkpoint_xy=(cx, cy),
        )
        return info, feats

    def _obs_full(self, state, err, rudder, sail) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder, sail)
        _, cp_feats = self._checkpoint_features(state)
        plan_mag = float(np.mean(np.abs(self._plan_norm)))
        return np.concatenate(
            [
                base,
                self._plan_norm.astype(np.float32),
                np.array([plan_mag], dtype=np.float32),
                cp_feats,
            ]
        )

    def _close_segment(self, captured: bool) -> None:
        ct = np.asarray(self._seg_ct, dtype=float)
        seg_idx = int(self._cp_idx) if not captured else int(self._cp_idx)
        # When capturing, current idx is the gate just hit.
        hit_idx = int(self._cp_idx) if captured else int(self._cp_idx)
        self._segment_stats.append(
            {
                "checkpoint_idx": hit_idx,
                "captured": bool(captured),
                "duration_s": float(self._integrator.t - self._seg_t0),
                "cte_rms": float(np.sqrt(np.mean(ct**2))) if ct.size else float("nan"),
                "mean_ct": float(np.mean(ct)) if ct.size else float("nan"),
            }
        )
        self._all_seg_paths.append(
            {
                "checkpoint_idx": hit_idx,
                "captured": bool(captured),
                "xs": list(self._seg_xs),
                "ys": list(self._seg_ys),
            }
        )
        self._seg_t0 = float(self._integrator.t)
        self._seg_ct = []
        self._seg_xs = []
        self._seg_ys = []

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._ensure_checkpoints()
        self._cp_idx = 0
        self._captures = 0
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        self._plan_norm[:] = 0.0
        self._segment_stats = []
        self._all_seg_paths = []
        self._seg_t0 = 0.0
        self._seg_ct = []
        self._seg_xs = []
        self._seg_ys = []
        st = self._integrator.y
        cp_info, _ = self._checkpoint_features(st)
        self._dist_cp_prev = float(cp_info["dist_to_checkpoint"])
        self._update_plan(self._plan_norm)
        err = self._guidance_errors(st)
        obs = self._obs_full(st, err, 0.0, self._hold_sail)
        info.update(cp_info)
        info["n_checkpoints"] = self.n_checkpoints
        info["captures_total"] = 0
        info["checkpoints_xy"] = self._checkpoints[:, :2].copy()
        return obs, info

    def step(self, action):
        assert self._integrator is not None
        self._update_plan(action)
        self._decision_count += 1

        reward_sum = 0.0
        err = self._guidance_errors(self._integrator.y)
        terminated = False
        truncated = False
        captured_this = False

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
            cp_info, _ = self._checkpoint_features(self._integrator.y)
            dist = float(cp_info["dist_to_checkpoint"])
            st = self._integrator.y
            self._seg_ct.append(float(err["cross_track"]))
            self._seg_xs.append(float(st[sim_module.POS_X]))
            self._seg_ys.append(float(st[sim_module.POS_Y]))

            r = self.w_approach * (self._dist_cp_prev - dist)
            self._dist_cp_prev = dist
            r -= self.w_cte * float(err["cross_track"])
            r -= self.w_plan * float(np.mean(np.abs(self._plan_norm)))

            speed = float(err["speed"])
            vmg = min(speed, HULL_SPEED) * math.cos(err["heading_err"])
            r += self.w_vmg * float(cp_info["upwind_alpha"]) * max(vmg, 0.0)

            tw = sim_module.environment[sim_module.TRUE_WIND]
            twa = wrap_pi(
                float(st[sim_module.YAW]) - (float(tw.direction) + math.pi)
            )
            if abs(twa) < NOGO_HALF:
                r -= 0.3 * (NOGO_HALF - abs(twa))

            if dist < self.capture_m and self._cp_idx < self.n_checkpoints:
                r += self.w_capture
                hit = int(self._cp_idx)
                self._captures += 1
                captured_this = True
                self._close_segment(captured=True)
                # fix last segment idx to the gate that was hit
                self._segment_stats[-1]["checkpoint_idx"] = hit
                self._all_seg_paths[-1]["checkpoint_idx"] = hit
                self._cp_idx += 1
                if self._cp_idx >= self.n_checkpoints:
                    truncated = True
                else:
                    cp_info, _ = self._checkpoint_features(self._integrator.y)
                    self._dist_cp_prev = float(cp_info["dist_to_checkpoint"])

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
        if (truncated or terminated) and self._seg_ct:
            self._close_segment(captured=False)

        obs = self._obs_full(
            self._integrator.y, err, self._applied_rudder, self._applied_sail
        )
        cp_info, _ = self._checkpoint_features(self._integrator.y)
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
            "plan_lat_norm": self._plan_norm.copy(),
            "captures_total": int(self._captures),
            "n_checkpoints": self.n_checkpoints,
            "checkpoint_captured": bool(captured_this),
            "segment_stats": list(self._segment_stats),
            "segment_paths": list(self._all_seg_paths),
            "checkpoints_xy": self._checkpoints[:, :2].copy(),
            "wind_direction_deg": float(math.degrees(tw.direction)),
            **cp_info,
        }
        return obs, float(reward_sum), terminated, truncated, info
