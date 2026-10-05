"""RL free maneuver waypoints (follow / tack / jibe) → spline → rudder law.

LinearMPC: the policy outputs ``n_waypoints`` local points as ``(Δs, lateral)``
in the path frame (small |lateral| = follow, large = tack/jibe corridor).

YawSMC: the policy outputs ``smc_n_points`` laterals at fixed Δs (v23: 5
spaced ~50 m, |lat|≤50 m). Those points form a local corridor; YawSMC tracks
LOS on it with a short maneuver lookahead (20 m) so a full lateral can rotate
``psi_d`` past 45°. FOLLOW keeps the long lookahead. A single point (n=1) is
the v19 heading offset on the global LOS.

Action mode ``maneuver``: the policy picks one of short tack, long tack, short
jibe, long jibe. ``maneuver_path`` builds that polyline and fillets the corner;
YawSMC tracks the smoothed path until the boat finishes it.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from gymnasium import spaces

import simulation as sim_module
from local_spline_planner import plan_local_from_free_waypoints, plan_local_state_traj
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML
from mpc_rl_alignment import run_py_path1_mpc
from path_guidance import (
    align_arc_to_forward_progress,
    lookahead_polyline_target,
    point_at_arc_length_geom,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from maneuver_path import (
    board_length_m,
    build_maneuver_corners,
    decode_maneuver,
    fillet_radius_m,
    fraction_along,
    smooth_polyline,
)
from sailboat_gym_env import HULL_SPEED, SailboatGymEnv
from sailboat_mpc_weights_env import RUNPY_CMD_SMOOTH_ALPHA, RUNPY_DEFAULT_WEIGHTS
from sailboat_rl_planner_mpc_env import build_offset_waypoints
from smc_yaw_controller import EventTriggeredYawSMC, YawSMC

_RUNPY_CFG = run_py_path1_mpc().cfg
NOGO_HALF = math.radians(45.0)


class SailboatRLManeuverWaypointEnv(SailboatGymEnv):
    """RL outputs free waypoints; spline + MPC execute follow/tack/jibe plans."""

    def __init__(
        self,
        *,
        n_waypoints: int = 2,
        n_local_points: int = 10,
        plan_period: float = 5.0,
        mpc_sample_ds_m: float = 2.0,
        mpc_densify: int = 6,
        mpc_smooth_window: int = 1,
        ds_min_m: float = 12.0,
        ds_max_m: float = 35.0,
        max_lat_m: float = 25.0,
        max_target_range_m: float = 55.0,
        lookahead_m: tuple[float, ...] = (80.0, 150.0),
        follow_waypoint_spacing_m: float = 20.0,
        follow_upwind_gate: float = 0.25,
        mpc_horizon: int = 50,
        rudder_law: str = "mpc",
        smc_lambda: float = 0.3,
        smc_k: float = 0.20,
        smc_phi: float = 0.30,
        smc_ff_gain: float = 1.0,
        smc_cascade: bool = False,
        smc_lambda_y: float = 0.015,
        smc_consistent_surface: bool = True,
        smc_lookahead_s: float = 30.0,
        smc_lookahead_m: Optional[float] = None,
        smc_lookahead_min_m: float = 80.0,
        smc_lookahead_maneuver_m: Optional[float] = 20.0,
        smc_n_points: int = 5,
        smc_point_ds_m: float = 50.0,
        smc_max_heading_offset_deg: float = 45.0,
        smc_no_go_clamp: bool = True,
        smc_tack_corridor_m: float = 40.0,
        smc_tack_min_hold_s: float = 12.0,
        smc_action_mode: str = "laterals",
        smc_tack_dwell_decisions: int = 8,
        et_smc_sigma: float = 0.08,
        et_smc_tmax: float = 0.5,
        gate_unlock_hold_decisions: int = 8,
        xy_only_ref: bool = True,
        w_lat: float = 0.35,
        w_vmg: float = 0.9,
        w_cte: float = 0.025,
        w_corridor: float = 0.15,
        w_sign_flip: float = 1.0,
        w_spacing: float = 0.08,
        w_turn: float = 0.25,
        w_move: float = 0.12,
        w_stall: float = 0.8,
        min_speed_mps: float = 0.45,
        min_wp_spacing_m: float = 12.0,
        lat_dwell_decisions: int = 4,
        corridor_lat_m: float = 18.0,
        max_dlat_per_wp_m: float = 8.0,
        max_plan_yaw_rate: float = 0.35,
        run_py_fidelity: bool = True,
        use_predefined_sail: bool = True,
        path_ids: Optional[list[int]] = None,
        **kwargs,
    ):
        if use_predefined_sail:
            kwargs.setdefault("sail_mode", "schedule")
        elif kwargs.get("sail_mode") is None:
            kwargs.setdefault(
                "sail_mode",
                "apparent_wind"
                if (run_py_fidelity or kwargs.get("match_run_py", False))
                else "free",
            )
        kwargs.setdefault("match_run_py", True)
        kwargs.setdefault("tacking_guidance", False)
        kwargs.setdefault("tiered_reward", False)
        kwargs.setdefault("reward_mode", "track")
        kwargs.setdefault("objective", "path")
        kwargs.setdefault("reference_progress_mode", "instant")
        # Give upwind tacks room before "stall" kills the episode.
        kwargs.setdefault("terminate_on_stall", False)
        super().__init__(**kwargs)
        # Optional multi-path training: resample path_id on each reset.
        if path_ids is None:
            self.train_path_ids = [int(self.path_id)]
        else:
            ids = [int(x) for x in path_ids if int(x) > 0]
            self.train_path_ids = ids if ids else [int(self.path_id)]

        self.run_py_fidelity = bool(run_py_fidelity)
        # Next 2 local points is enough for a short follow/tack corridor.
        self.n_waypoints = max(2, int(n_waypoints))
        # Match / exceed a short local knot count for classic waypoint MPC.
        self.n_local_points = max(2, int(n_local_points))
        self.mpc_sample_ds_m = float(mpc_sample_ds_m)
        self.mpc_densify = max(2, int(mpc_densify))
        self.mpc_smooth_window = max(1, int(mpc_smooth_window))
        self.plan_period = float(plan_period)
        self.ds_min_m = float(ds_min_m)
        self.ds_max_m = float(max(ds_max_m, ds_min_m + 1.0))
        self.max_lat_m = float(max_lat_m)
        self.max_target_range_m = float(max(10.0, max_target_range_m))
        self.lookahead_m = tuple(
            float(x) for x in lookahead_m if float(x) > 0.0
        ) or (80.0, 150.0)
        self.follow_waypoint_spacing_m = float(max(5.0, follow_waypoint_spacing_m))
        self.follow_upwind_gate = float(np.clip(follow_upwind_gate, 0.0, 1.0))
        self.xy_only_ref = bool(xy_only_ref)
        self.w_lat = float(w_lat)
        self.w_vmg = float(w_vmg)
        self.w_cte = float(w_cte)
        self.w_corridor = float(w_corridor)
        self.w_sign_flip = float(w_sign_flip)
        self.w_spacing = float(w_spacing)
        self.w_turn = float(w_turn)
        self.w_move = float(w_move)
        self.w_stall = float(w_stall)
        self.min_speed_mps = float(min_speed_mps)
        self.min_wp_spacing_m = float(min_wp_spacing_m)
        self.lat_dwell_decisions = max(1, int(lat_dwell_decisions))
        self.corridor_lat_m = float(corridor_lat_m)
        self.max_dlat_per_wp_m = float(max(0.0, max_dlat_per_wp_m))
        self.max_plan_yaw_rate = float(max(0.0, max_plan_yaw_rate))
        self._substeps = max(1, int(round(self.plan_period / self.sample_time)))
        self.max_steps = max(1, int(self.episode_seconds / self.plan_period))

        law = str(rudder_law).strip().lower()
        if law not in ("mpc", "smc", "et_smc"):
            raise ValueError(
                "rudder_law must be 'mpc', 'smc', or 'et_smc', got %r" % rudder_law
            )
        self.rudder_law = law
        self.smc_lambda = float(smc_lambda)
        self.smc_k = float(smc_k)
        self.smc_phi = float(smc_phi)
        self.smc_ff_gain = float(np.clip(smc_ff_gain, 0.0, 2.0))
        self.smc_cascade = bool(smc_cascade)
        self.smc_lambda_y = float(max(0.0, smc_lambda_y))
        self.smc_consistent_surface = bool(smc_consistent_surface)
        self.et_smc_sigma = float(max(1e-4, et_smc_sigma))
        self.et_smc_tmax = float(max(self.sample_time, et_smc_tmax))
        self.smc_lookahead_s = float(smc_lookahead_s)
        self.smc_lookahead_m = None if smc_lookahead_m is None else float(smc_lookahead_m)
        self.smc_lookahead_min_m = float(max(1.0, smc_lookahead_min_m))
        self.smc_lookahead_maneuver_m = (
            None
            if smc_lookahead_maneuver_m is None
            else float(max(1.0, smc_lookahead_maneuver_m))
        )
        self.smc_n_points = max(1, int(smc_n_points))
        self.smc_point_ds_m = float(max(8.0, smc_point_ds_m))
        self.smc_max_heading_offset = math.radians(
            max(5.0, float(smc_max_heading_offset_deg))
        )
        self.smc_no_go_clamp = bool(smc_no_go_clamp)
        self.smc_tack_corridor_m = float(max(5.0, smc_tack_corridor_m))
        self.smc_tack_min_hold_steps = max(
            1, int(round(float(smc_tack_min_hold_s) / self.sample_time))
        )
        self.gate_unlock_hold_decisions = max(0, int(gate_unlock_hold_decisions))
        act_mode = str(smc_action_mode).strip().lower()
        if act_mode not in ("laterals", "tack", "maneuver", "waypoints"):
            raise ValueError(
                "smc_action_mode must be 'laterals', 'tack', 'maneuver', or 'waypoints', got %r"
                % smc_action_mode
            )
        self.smc_action_mode = act_mode
        self.smc_tack_dwell_decisions = max(1, int(smc_tack_dwell_decisions))

        if self._uses_smc and self.smc_action_mode == "waypoints":
            # Same continuous (Δs, lat) actions as MPC; cascade/YawSMC tracks the spline.
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2 * self.n_waypoints,), dtype=np.float32
            )
            self._obs_dim = 16 + 2 * self.n_waypoints + 2
        elif self._uses_smc:
            n_act = 1 if self.smc_action_mode in ("tack", "maneuver") else int(self.smc_n_points)
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(n_act,), dtype=np.float32
            )
            # base 16 + last offsets + |cmd| + upwind
            self._obs_dim = 16 + n_act + 2
        else:
            # Per waypoint: (Δs_norm, lat_norm) in [-1, 1]
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2 * self.n_waypoints,), dtype=np.float32
            )
            # base 16 + last plan (2*n_wp) + mean|lat| + upwind
            self._obs_dim = 16 + 2 * self.n_waypoints + 2
        self.observation_space = spaces.Box(
            low=-np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            high=np.ones(self._obs_dim, dtype=np.float32) * 5.0,
            dtype=np.float32,
        )
        # Table-style waypoint MPC (position refs). Dense local knots still help.
        self._mpc_horizon = int(mpc_horizon)
        self._local_geom = None
        self._rebuild_inner()
        self._cmd_smooth_alpha = RUNPY_CMD_SMOOTH_ALPHA if self.run_py_fidelity else 0.0
        self._local_traj: Optional[np.ndarray] = None
        self._plan_xy: Optional[np.ndarray] = None
        self._plan_lat: np.ndarray = np.zeros(self.n_waypoints, dtype=np.float32)
        self._action_raw: np.ndarray = np.zeros(self.action_space.shape, dtype=np.float32)
        self._heading_offset: float = 0.0
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = 0.0
        self._applied_rudder = 0.0
        self._applied_sail = 0.0
        self._committed_sign = 0  # -1 / 0 / +1 corridor side
        self._sign_hold_left = 0
        self._last_flip = False
        self._tack_side = 0  # -1 / 0 / +1 close-hauled side while clamped
        self._tack_hold_steps = 0
        self._tack_cte_prev = 0.0
        self._rl_tack_side = 0  # RL-commanded side ("tack" action mode)
        self._tack_dwell_left = 0
        self._maneuver_name = ""
        self._maneuver_active = False
        self._maneuver_poly: Optional[np.ndarray] = None
        self._maneuver_steps_left = 0
        self._unlock_hold_left = 0
        self._force_follow_cached = True
        self._mpc_path_id = int(self.path_id)

    @property
    def _uses_smc(self) -> bool:
        return self.rudder_law in ("smc", "et_smc")

    def _initial_state(self) -> np.ndarray:
        """Surge along a sailable heading so the rudder law never starts from rest."""
        x0 = super()._initial_state()
        yaw0 = float(x0[sim_module.YAW])
        if self._upwind_alpha(yaw0) >= self.follow_upwind_gate:
            # Upwind start: heading into the no-go gives no drive at all, so the
            # episode used to begin stalled and spinning. Start close-hauled on
            # the nearer tack instead.
            yaw0 = self._close_hauled_heading(yaw0)
            x0[sim_module.YAW] = yaw0
        # Enough way-on that the getaway heading-hold can build speed instead
        # of handing a near-rest state to the inner rudder law (origin pirouette).
        v0 = 2.2
        x0[sim_module.VEL_X] = v0 * math.cos(yaw0)
        x0[sim_module.VEL_Y] = v0 * math.sin(yaw0)
        return x0

    def _wind_from(self) -> float:
        tw = sim_module.environment[sim_module.TRUE_WIND]
        return float(tw.direction) + math.pi

    def _close_hauled_heading(self, heading: float, side: int = 0) -> float:
        """Nearest (or given-side) close-hauled limit to ``heading``."""
        wind_from = self._wind_from()
        if side == 0:
            side = 1 if wrap_pi(float(heading) - wind_from) >= 0.0 else -1
        return wrap_pi(wind_from + float(np.sign(side)) * NOGO_HALF)

    def _rebuild_inner(self) -> None:
        """Build LinearMPC, continuous YawSMC, or event-triggered YawSMC."""
        self._mpc = None
        self._smc = None
        if self._uses_smc:
            # Realistic sailboat rudder ~±35° (env match_run_py still uses ±60° for MPC).
            smc_delta_max = min(float(self.max_rudder), math.radians(35.0))
            kw = dict(
                lambda_psi=float(self.smc_lambda),
                k_psi=float(self.smc_k),
                phi_psi=float(self.smc_phi),
                ff_gain=float(self.smc_ff_gain),
                cascade=bool(self.smc_cascade),
                lambda_y=float(self.smc_lambda_y),
                max_rudder_angle=smc_delta_max,
                consistent_surface=bool(self.smc_consistent_surface),
                min_turn_radius_m=8.0,
            )
            if self.rudder_law == "et_smc":
                self._smc = EventTriggeredYawSMC(
                    self.sample_time,
                    sigma=float(self.et_smc_sigma),
                    t_max=float(self.et_smc_tmax),
                    **kw,
                )
            else:
                self._smc = YawSMC(self.sample_time, **kw)
        else:
            ref_mode = "waypoint" if self.xy_only_ref else "arclength"
            self._mpc = LinearMPCFromYAML(
                LinearMPCConfig(
                    horizon=int(self._mpc_horizon),
                    dt=self.sample_time,
                    reference_mode=ref_mode,
                    **{k: float(RUNPY_DEFAULT_WEIGHTS[k]) for k in RUNPY_DEFAULT_WEIGHTS},
                    Q_act=float(_RUNPY_CFG.Q_act),
                    W_no_go_zone=float(_RUNPY_CFG.W_no_go_zone),
                )
            )
        self._mpc_path_id = int(self.path_id)

    def _set_local_traj(self, traj: Optional[np.ndarray]) -> None:
        self._local_traj = None if traj is None else np.asarray(traj, dtype=float)
        self._local_geom = None
        if self._local_traj is not None and self._local_traj.shape[0] >= 2:
            self._local_geom = prepare_polyline_geometry(self._local_traj[:, :2], False)

    def _smc_lookahead_dist(self, speed: float, *, maneuver: bool = False) -> float:
        # Short L when RL laterals are on so LOS sits on the first offset
        # chord (atan(lat/Δs) ~ 45°) instead of 100 m down a path-parallel
        # corridor. FOLLOW keeps the long L that already beats under the clamp.
        if maneuver and self.smc_lookahead_maneuver_m is not None:
            return max(1.0, float(self.smc_lookahead_maneuver_m))
        if self.smc_lookahead_m is not None:
            return max(1.0, float(self.smc_lookahead_m))
        return max(self.smc_lookahead_min_m, float(speed) * float(self.smc_lookahead_s))

    def _local_heading_ref(self, state: np.ndarray) -> float:
        """LOS to a future path sample: γ(s* + L), plus optional heading offset."""
        use_corridor = (
            self._uses_smc
            and self.smc_n_points >= 2
            and self._local_geom is not None
            and float(np.mean(np.abs(self._plan_lat))) > 0.5
        )
        use_local = self._maneuver_active or use_corridor or (
            not self._uses_smc
            and self._local_geom is not None
            and float(np.mean(np.abs(self._plan_lat))) > 0.5
        )
        geom = self._local_geom if use_local else self._path_geom
        if geom is None:
            return float(state[sim_module.YAW])
        px = float(state[sim_module.POS_X])
        py = float(state[sim_module.POS_Y])
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        L = 12.0 if self._maneuver_active else self._smc_lookahead_dist(speed, maneuver=use_local)
        lx, ly, _, _, _, tangent = lookahead_polyline_target(geom, px, py, L, None)
        dx, dy = float(lx) - px, float(ly) - py
        raw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else float(tangent)
        if self.smc_n_points <= 1 and not self._maneuver_active:
            raw = wrap_pi(raw + float(self._heading_offset))
        if not self._maneuver_active:
            raw = self._clamp_no_go(raw, state)
        prev = getattr(self, "_smc_psi_d", None)
        if prev is None:
            self._smc_psi_d = raw
            return raw
        step = wrap_pi(raw - float(prev))
        max_step = math.radians(20.0) * float(self.sample_time)
        self._smc_psi_d = wrap_pi(float(prev) + float(np.clip(step, -max_step, max_step)))
        return float(self._smc_psi_d)

    def _signed_cte_on_path(self, px: float, py: float) -> float:
        """Signed cross-track on the global path (+ = left of the tangent)."""
        if self._path_geom is None:
            return 0.0
        s, _, _ = project_point_on_polyline_geom(self._path_geom, px, py)
        qx, qy, _ = point_at_arc_length_geom(self._path_geom, float(s))
        th = float(tangent_heading_at_arc_length_geom(self._path_geom, float(s)))
        return float(
            -math.sin(th) * (float(px) - float(qx))
            + math.cos(th) * (float(py) - float(qy))
        )

    def _clamp_no_go(self, psi_d: float, state: np.ndarray) -> float:
        """Never command a heading inside the no-go: sail the close-hauled limit.

        The side is committed and held, so the boat beats on one tack instead of
        oscillating through irons, and flips only once it has left the corridor
        and stopped closing on the path.
        """
        if not self.smc_no_go_clamp:
            return float(psi_d)
        wind_from = self._wind_from()
        if abs(wrap_pi(float(psi_d) - wind_from)) >= NOGO_HALF:
            self._tack_side = 0
            self._tack_hold_steps = 0
            return float(psi_d)
        if self.smc_action_mode == "tack" and self._rl_tack_side != 0:
            # RL owns the side: no auto pick, no corridor flip.
            self._tack_side = int(self._rl_tack_side)
            return self._close_hauled_heading(0.0, side=self._tack_side)
        px = float(state[sim_module.POS_X])
        py = float(state[sim_module.POS_Y])
        cte = self._signed_cte_on_path(px, py)
        if self._tack_side == 0:
            self._tack_side = 1 if wrap_pi(
                float(state[sim_module.YAW]) - wind_from
            ) >= 0.0 else -1
            self._tack_hold_steps = 0
        else:
            self._tack_hold_steps += 1
            stale = abs(cte) >= float(getattr(self, "_tack_cte_prev", 0.0)) - 1e-3
            if (
                self._tack_hold_steps >= self.smc_tack_min_hold_steps
                and abs(cte) > self.smc_tack_corridor_m
                and stale
            ):
                self._tack_side = -self._tack_side
                self._tack_hold_steps = 0
        self._tack_cte_prev = abs(cte)
        return self._close_hauled_heading(0.0, side=self._tack_side)

    def zero_action(self) -> np.ndarray:
        return np.zeros(self.action_space.shape, dtype=np.float32)

    @staticmethod
    def follow_action(n_waypoints: int = 2, heading_offset: bool = False) -> np.ndarray:
        """Zero command: on-path laterals (MPC) or zero heading offset (SMC)."""
        if heading_offset:
            return np.zeros(max(1, int(n_waypoints)), dtype=np.float32)
        return np.zeros(2 * int(n_waypoints), dtype=np.float32)

    def _is_follow_action(self, action: np.ndarray) -> bool:
        a = np.asarray(action, dtype=float).reshape(-1)
        if self._uses_smc and self.smc_action_mode != "waypoints":
            return a.size == 0 or float(np.max(np.abs(a))) < 1e-3
        if a.size < 2:
            return True
        # Odd indices are lateral commands; near-zero => FOLLOW ablation.
        return float(np.max(np.abs(a[1::2]))) < 1e-3

    def _commit_sign(self, desired: int) -> None:
        self._last_flip = False
        if desired != 0:
            if self._committed_sign == 0:
                self._committed_sign = desired
                self._sign_hold_left = self.lat_dwell_decisions
            elif desired != self._committed_sign:
                if self._sign_hold_left <= 0:
                    self._committed_sign = desired
                    self._sign_hold_left = self.lat_dwell_decisions
                    self._last_flip = True
            else:
                self._sign_hold_left = max(0, self._sign_hold_left - 1)
        else:
            if self._sign_hold_left <= 0:
                self._committed_sign = 0
            else:
                self._sign_hold_left -= 1

    def _decode_heading_offset(self, action: np.ndarray) -> float:
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        self._action_raw = np.array([a], dtype=np.float32)
        raw = a * self.smc_max_heading_offset
        dead = 0.08 * self.smc_max_heading_offset
        desired = 0
        if abs(raw) > dead:
            desired = 1 if raw > 0.0 else -1
        self._commit_sign(desired)
        if self._committed_sign != 0 and abs(raw) > 1e-9:
            return float(self._committed_sign * abs(raw))
        return float(raw)

    def _decode_tack_side(self, action: np.ndarray) -> int:
        """1-D action → committed tack side in {-1, 0, +1}, held for a dwell.

        0 means "let the beat pick the side"; ±1 pins the close-hauled limit, so
        flipping the sign *is* the tack command.
        """
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        self._action_raw = np.array([a], dtype=np.float32)
        want = 0 if abs(a) < 0.33 else (1 if a > 0.0 else -1)
        self._last_flip = False
        if self._tack_dwell_left > 0:
            self._tack_dwell_left -= 1
            return int(self._rl_tack_side)
        if want != self._rl_tack_side:
            self._last_flip = bool(want != 0 and self._rl_tack_side != 0)
            self._tack_dwell_left = self.smc_tack_dwell_decisions
            self._rl_tack_side = want
        return int(self._rl_tack_side)

    def _decode_smc_points(
        self, action: np.ndarray, boat_xy: Optional[tuple[float, float]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Five (or n) laterals at fixed Δs → corridor SMC can LOS-track."""
        assert self._path_geom is not None
        n = int(self.smc_n_points)
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if a.size < n:
            a = np.pad(a, (0, n - a.size))
        a = a[:n]
        self._action_raw = a.astype(np.float32)

        speed = 0.0
        if self._integrator is not None:
            st = self._integrator.y
            speed = math.hypot(float(st[sim_module.VEL_X]), float(st[sim_module.VEL_Y]))
        speed_scale = float(np.clip(speed / max(self.min_speed_mps, 1e-3), 0.55, 1.0))
        lat_cap = self.max_lat_m * speed_scale
        raw_lats = a * lat_cap
        mean_signed = float(np.mean(raw_lats))
        desired = 0
        if abs(mean_signed) > 0.15 * max(lat_cap, 1.0):
            desired = 1 if mean_signed > 0.0 else -1
        self._commit_sign(desired)

        bx = by = None
        if boat_xy is not None:
            bx, by = float(boat_xy[0]), float(boat_xy[1])
        elif self._integrator is not None:
            st = self._integrator.y
            bx = float(st[sim_module.POS_X])
            by = float(st[sim_module.POS_Y])

        perim = max(float(self._path_geom.perim), 1e-6)
        s = float(self._planner_s(boat_xy=(bx, by) if bx is not None else None))
        xy = np.zeros((n, 2), dtype=float)
        lats = np.zeros(n, dtype=float)
        ds = self.smc_point_ds_m
        for i in range(n):
            mag = abs(float(raw_lats[i]))
            if self._committed_sign != 0 and mag > 1e-6:
                lat = self._committed_sign * mag
            else:
                lat = float(raw_lats[i])
            lat = float(np.clip(lat, -lat_cap, lat_cap))
            if i > 0 and self.max_dlat_per_wp_m > 0.0:
                prev = float(lats[i - 1])
                lat = float(
                    np.clip(
                        lat,
                        prev - self.max_dlat_per_wp_m,
                        prev + self.max_dlat_per_wp_m,
                    )
                )
            if getattr(self, "_path_closed", False):
                s = (s + ds) % perim
            else:
                s = min(perim, s + ds)
            px, py, _ = point_at_arc_length_geom(self._path_geom, s)
            th = tangent_heading_at_arc_length_geom(self._path_geom, s)
            nx, ny = -math.sin(th), math.cos(th)
            xy[i, 0] = px + lat * nx
            xy[i, 1] = py + lat * ny
            lats[i] = lat
        self._plan_lat = lats.astype(np.float32)
        return xy, lats

    def _decode_waypoints(
        self, action: np.ndarray, boat_xy: Optional[tuple[float, float]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (xy Mx2, lat M) from action with lateral + range clamps."""
        assert self._path_geom is not None
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        if a.size < 2 * self.n_waypoints:
            a = np.pad(a, (0, 2 * self.n_waypoints - a.size))
        a = a[: 2 * self.n_waypoints]
        self._action_raw = a.astype(np.float32)

        # Shrink allowed lateral when slow — but keep enough room to open a rescue
        # corridor (pure 0.25× capped |lat| was killing escapes when stalled).
        speed = 0.0
        if self._integrator is not None:
            st = self._integrator.y
            speed = math.hypot(float(st[sim_module.VEL_X]), float(st[sim_module.VEL_Y]))
        speed_scale = float(np.clip(speed / max(self.min_speed_mps, 1e-3), 0.55, 1.0))
        lat_cap = self.max_lat_m * speed_scale

        raw_lats = []
        for i in range(self.n_waypoints):
            lat_n = float(a[2 * i + 1])
            raw_lats.append(lat_n * lat_cap)
        raw_lats = np.asarray(raw_lats, dtype=float)
        mean_signed = float(np.mean(raw_lats))
        desired = 0
        if abs(mean_signed) > 0.15 * max(lat_cap, 1.0):
            desired = 1 if mean_signed > 0.0 else -1
        self._commit_sign(desired)

        bx = by = None
        if boat_xy is not None:
            bx, by = float(boat_xy[0]), float(boat_xy[1])
        elif self._integrator is not None:
            st = self._integrator.y
            bx = float(st[sim_module.POS_X])
            by = float(st[sim_module.POS_Y])

        perim = max(float(self._path_geom.perim), 1e-6)
        s = float(self._planner_s(boat_xy=(bx, by) if bx is not None else None))
        xy = np.zeros((self.n_waypoints, 2), dtype=float)
        lats = np.zeros(self.n_waypoints, dtype=float)
        for i in range(self.n_waypoints):
            ds_n = float(a[2 * i])
            ds = self.ds_min_m + 0.5 * (ds_n + 1.0) * (self.ds_max_m - self.ds_min_m)
            mag = abs(float(raw_lats[i]))
            # Sign dwell only (no forced minimum |lat| — that was forcing ~9–35 m jumps).
            if self._committed_sign != 0 and mag > 1e-6:
                lat = self._committed_sign * mag
            else:
                lat = float(raw_lats[i])
            lat = float(np.clip(lat, -lat_cap, lat_cap))
            # Limit lateral jump between consecutive WPs (smoother corridor).
            if i > 0 and self.max_dlat_per_wp_m > 0.0:
                prev = float(lats[i - 1])
                lat = float(
                    np.clip(
                        lat,
                        prev - self.max_dlat_per_wp_m,
                        prev + self.max_dlat_per_wp_m,
                    )
                )
            if getattr(self, "_path_closed", False):
                s = (s + ds) % perim
            else:
                s = min(perim, s + ds)
            px, py, _ = point_at_arc_length_geom(self._path_geom, s)
            th = tangent_heading_at_arc_length_geom(self._path_geom, s)
            nx, ny = -math.sin(th), math.cos(th)
            tx = px + lat * nx
            ty = py + lat * ny
            if abs(lat) > 0.5 and bx is not None and by is not None:
                dx, dy = tx - bx, ty - by
                dist = math.hypot(dx, dy)
                dist_to_path = math.hypot(bx - px, by - py)
                # If already off-path, keep WPs on the path (don't drag them with the boat).
                if dist > self.max_target_range_m and dist > 1e-6 and dist_to_path < 12.0:
                    scale = self.max_target_range_m / dist
                    tx = bx + dx * scale
                    ty = by + dy * scale
                    lat = (tx - px) * nx + (ty - py) * ny
                    lat = float(np.clip(lat, -lat_cap, lat_cap))
            xy[i, 0] = tx
            xy[i, 1] = ty
            lats[i] = lat
        self._plan_lat = lats.astype(np.float32)
        return xy, lats

    def _update_follow_plan(self, state: np.ndarray) -> None:
        """Baseline-like on-path local plan (matches table FOLLOW / zero-offset planner)."""
        assert self._path_geom is not None
        if not self._uses_smc:
            self._action_raw = self.zero_action()
            self._plan_lat = np.zeros(self.n_waypoints, dtype=np.float32)
            self._committed_sign = 0
        s0 = float(self._planner_s(state=state))
        zeros = np.zeros(max(1, self.n_local_points - 1), dtype=float)
        pts = build_offset_waypoints(
            self._path_geom,
            s0,
            zeros,
            ds=self.follow_waypoint_spacing_m,
            max_lat_m=1.0,
        )
        # Drop the s0 knot for plan_xy display (lookahead WPs only).
        self._plan_xy = pts[1 : 1 + self.n_waypoints].copy() if pts.shape[0] > 1 else pts.copy()
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        self._set_local_traj(
            plan_local_state_traj(
                self._path_geom,
                np.zeros((0, 3), dtype=float),  # unused when baseline_like
                s_progress=s0,
                speed=max(0.5, speed),
                n_points=self.n_local_points,
                waypoint_spacing_m=self.follow_waypoint_spacing_m,
                boat_xy=(float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])),
                baseline_like=True,
            )
        )

    def _obs_full(self, state, err, rudder, sail) -> np.ndarray:
        base = self._obs_from_err(state, err, rudder, sail)
        # Worse of "now" and path heading in 80–150 m, so tacks can start early.
        upwind = self._effective_upwind(state, err)
        lat_mag = self._command_mag()
        return np.concatenate(
            [
                base,
                self._action_raw.astype(np.float32),
                np.array([lat_mag, upwind], dtype=np.float32),
            ]
        )

    def _command_mag(self) -> float:
        """Normalized |command| in [0, 1]: heading offset (SMC) or mean |lat| (MPC)."""
        if self._uses_smc:
            if self.smc_action_mode == "tack":
                return float(abs(int(self._rl_tack_side)))
            if self.smc_n_points <= 1:
                return float(
                    min(
                        1.0,
                        abs(self._heading_offset) / max(self.smc_max_heading_offset, 1e-6),
                    )
                )
            return float(np.mean(np.abs(self._action_raw))) if self._action_raw.size else 0.0
        return float(np.mean(np.abs(self._plan_lat))) / max(self.max_lat_m, 1.0)

    def _planner_s(
        self,
        state: Optional[np.ndarray] = None,
        boat_xy: Optional[tuple[float, float]] = None,
    ) -> float:
        """Arc-length to plan from: boat projection, not the (possibly reset) reward s."""
        assert self._path_geom is not None
        perim = max(float(self._path_geom.perim), 1e-6)
        if boat_xy is not None:
            px, py = float(boat_xy[0]), float(boat_xy[1])
        elif state is not None:
            px = float(state[sim_module.POS_X])
            py = float(state[sim_module.POS_Y])
        elif self._integrator is not None:
            st = self._integrator.y
            px = float(st[sim_module.POS_X])
            py = float(st[sim_module.POS_Y])
        else:
            return float(np.clip(self._path_s_progress, 0.0, perim))
        s_raw, _, _ = project_point_on_polyline_geom(self._path_geom, px, py)
        s_prog = float(self._path_s_progress)
        if self._path_closed:
            s_raw = align_arc_to_forward_progress(float(s_raw), s_prog, perim)
            # Prefer the further-along of progress vs projection so tacks don't
            # replan behind the boat, but never snap backward to the origin.
            d = float(s_raw) - s_prog
            if d < -0.5 * perim:
                d += perim
            elif d > 0.5 * perim:
                d -= perim
            if d >= -15.0:
                s = float((s_prog + max(0.0, d)) % perim)
            else:
                s = float(s_prog % perim)
        else:
            s = float(max(s_prog, s_raw))
        return s

    def _upwind_alpha(self, ref_heading: float) -> float:
        tw = sim_module.environment[sim_module.TRUE_WIND]
        wind_from = float(tw.direction) + math.pi
        course_off = abs(wrap_pi(ref_heading - wind_from))
        return float(np.clip((NOGO_HALF - course_off) / NOGO_HALF, 0.0, 1.0))

    def _path_upwind_at_s(self, s: float) -> float:
        assert self._path_geom is not None
        th = float(tangent_heading_at_arc_length_geom(self._path_geom, float(s)))
        return self._upwind_alpha(th)

    def _upcoming_upwind(self, state: np.ndarray) -> float:
        """Max no-go of the path tangent over lookahead_m."""
        if self._path_geom is None:
            return 0.0
        s0 = float(self._planner_s(state=state))
        perim = max(float(self._path_geom.perim), 1e-6)
        closed = bool(getattr(self, "_path_closed", False))
        ahead = 0.0
        for ds in self.lookahead_m:
            s = (s0 + float(ds)) % perim if closed else min(perim, s0 + float(ds))
            ahead = max(ahead, self._path_upwind_at_s(s))
        return float(ahead)

    def _effective_upwind(self, state: np.ndarray, err: dict) -> float:
        now = self._upwind_alpha(float(err["ref_heading"]))
        return float(max(now, self._upcoming_upwind(state)))

    def _tracking_healthy(self, state: np.ndarray, err: dict) -> bool:
        """True when the on-path inner loop is tracking — RL should stay out."""
        speed = float(err.get("speed", 0.0))
        cte = abs(float(err.get("cross_track", 0.0)))
        yaw_rate = abs(float(state[sim_module.YAW_RATE]))
        if speed < 1.25 * self.min_speed_mps:
            return False
        if cte > 10.0:
            return False
        if speed < 1.0 and yaw_rate > 0.4:
            return False
        return True

    def _should_force_follow(self, state: np.ndarray, err: dict) -> bool:
        """FOLLOW unless unsailable *and* tracking is failing, or the boat is lost."""
        cte = abs(float(err.get("cross_track", 0.0)))
        speed = float(err.get("speed", 0.0))
        dt = max(self.sample_time, 1e-3)
        unsailable = self._effective_upwind(state, err) >= self.follow_upwind_gate
        if unsailable and not self._tracking_healthy(state, err):
            return False
        yaw_rate = abs(float(state[sim_module.YAW_RATE]))
        spinning = speed < 1.5 and yaw_rate > 0.4
        lost = cte > 25.0 or (
            spinning and self._sim_step_count > int(8.0 / dt)
        ) or (
            speed < 0.6 * self.min_speed_mps
            and self._sim_step_count > int(15.0 / dt)
        )
        return not lost

    def _gate_force_follow(self, state: np.ndarray, err: dict) -> bool:
        """Gate with dwell: once unlocked, stay unlocked long enough to maneuver.

        Re-locking mid-tack hands the boat back to on-path LOS half way through
        the turn, which reads as an aborted maneuver.
        """
        raw = self._should_force_follow(state, err)
        if not raw:
            self._unlock_hold_left = self.gate_unlock_hold_decisions
        elif self._unlock_hold_left > 0:
            self._unlock_hold_left -= 1
            raw = False
        self._force_follow_cached = bool(raw)
        return bool(raw)

    def _lap_progress_from_err(self, err: dict) -> float:
        """Cumulative lap fraction (1.0 = one full circuit / path end)."""
        perim = max(float(self._path_geom.perim), 1e-6)
        tracker = getattr(self, "_checkpoint_tracker", None)
        if tracker is not None:
            n = max(int(tracker.checkpoints.shape[0]), 1)
            capt = int(err.get("checkpoints_captured", tracker.captures_total))
            s = float(err.get("s_progress", 0.0))
            leg = max(perim / float(n), 1.0)
            # s_progress is global (no longer reset per vertex).
            frac = float(np.clip((s - capt * leg) / leg, 0.0, 1.0))
            return float(capt + frac) / float(n)
        return float(err.get("s_progress", 0.0)) / perim

    def _clear_maneuver(self) -> None:
        self._maneuver_name = ""
        self._maneuver_active = False
        self._maneuver_poly = None
        self._maneuver_steps_left = 0

    def _update_maneuver_plan(self, action: np.ndarray, state: np.ndarray) -> None:
        """Latch one predefined plan and keep its smoothed path until it is done."""
        boat = (float(state[sim_module.POS_X]), float(state[sim_module.POS_Y]))
        if (
            self._maneuver_active
            and self._maneuver_poly is not None
            and self._maneuver_steps_left > 0
            and fraction_along(self._maneuver_poly, boat) < 0.85
        ):
            self._maneuver_steps_left -= 1
            return
        name = decode_maneuver(action)
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        self._action_raw = np.array([a], dtype=np.float32)
        self._heading_offset = 0.0
        corners = build_maneuver_corners(
            name,
            boat,
            float(state[sim_module.YAW]),
            self._wind_from(),
        )
        smooth = smooth_polyline(
            corners,
            radius_m=fillet_radius_m(name),
            ds_m=min(2.0, max(0.5, 0.2 * board_length_m(name))),
        )
        length = board_length_m(name)
        hold_s = 2.0 * length / 1.2
        self._maneuver_name = name
        self._maneuver_active = True
        self._maneuver_poly = smooth
        self._maneuver_steps_left = max(1, int(math.ceil(hold_s / max(self.plan_period, 1e-3))))
        self._plan_xy = corners
        self._plan_lat = np.array([length], dtype=np.float32)
        traj = np.zeros((smooth.shape[0], 5), dtype=float)
        traj[:, :2] = smooth
        self._set_local_traj(traj)

    def _update_plan(self, action: np.ndarray, state: np.ndarray) -> None:
        err = self._guidance_errors(state, advance_checkpoint=False)
        force_follow = self._gate_force_follow(state, err)
        if self._uses_smc:
            # Maneuver mode always executes the chosen plan. The follow gate
            # would delete the fillet as soon as cross-track looks small.
            if self.smc_action_mode == "maneuver" and not self._is_follow_action(action):
                self._update_maneuver_plan(action, state)
                return
            if self._is_follow_action(action) or force_follow:
                self._clear_maneuver()
                self._heading_offset = 0.0
                self._action_raw = self.zero_action()
                self._committed_sign = 0
                self._sign_hold_left = 0
                self._last_flip = False
                self._rl_tack_side = 0
                self._tack_dwell_left = 0
                if self.smc_action_mode == "tack":
                    n_lat = 1
                elif self.smc_action_mode == "waypoints":
                    n_lat = self.n_waypoints
                else:
                    n_lat = self.smc_n_points
                self._plan_lat = np.zeros(n_lat, dtype=np.float32)
                self._update_follow_plan(state)
                return
            if self.smc_action_mode == "tack":
                side = self._decode_tack_side(action)
                self._heading_offset = 0.0
                self._plan_lat = np.array([float(side)], dtype=np.float32)
                self._update_follow_plan(state)
                return
            if self.smc_action_mode == "waypoints":
                boat = (float(state[sim_module.POS_X]), float(state[sim_module.POS_Y]))
                xy, _ = self._decode_waypoints(action, boat_xy=boat)
                self._heading_offset = 0.0
                self._plan_xy = xy
                speed = math.hypot(
                    float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y])
                )
                self._set_local_traj(
                    plan_local_from_free_waypoints(
                        xy,
                        geom=self._path_geom,
                        s_progress=float(self._planner_s(state=state, boat_xy=boat)),
                        speed=max(0.5, speed),
                        n_out=self.n_local_points,
                        boat_xy=boat,
                        densify=self.mpc_densify,
                        sample_ds_m=self.mpc_sample_ds_m,
                        smooth_window=self.mpc_smooth_window,
                        max_yaw_rate=self.max_plan_yaw_rate,
                    )
                )
                return
            if self.smc_n_points <= 1:
                self._heading_offset = self._decode_heading_offset(action)
                self._plan_lat = np.array(
                    [math.degrees(self._heading_offset)], dtype=np.float32
                )
                self._update_follow_plan(state)
                return
            boat = (float(state[sim_module.POS_X]), float(state[sim_module.POS_Y]))
            xy, lats = self._decode_smc_points(action, boat_xy=boat)
            self._heading_offset = 0.0
            self._plan_xy = xy
            self._plan_lat = lats.astype(np.float32)
            speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
            self._set_local_traj(
                plan_local_from_free_waypoints(
                    xy,
                    geom=self._path_geom,
                    s_progress=float(self._planner_s(state=state, boat_xy=boat)),
                    speed=max(0.5, speed),
                    n_out=self.n_local_points,
                    boat_xy=boat,
                    densify=self.mpc_densify,
                    sample_ds_m=self.mpc_sample_ds_m,
                    smooth_window=self.mpc_smooth_window,
                    max_yaw_rate=self.max_plan_yaw_rate,
                )
            )
            return
        # FOLLOW ablation / near-zero laterals → baseline on-path local plan.
        if self._is_follow_action(action):
            self._update_follow_plan(state)
            return
        if force_follow:
            self._update_follow_plan(state)
            return
        boat = (float(state[sim_module.POS_X]), float(state[sim_module.POS_Y]))
        xy, _ = self._decode_waypoints(action, boat_xy=boat)
        self._plan_xy = xy
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        self._set_local_traj(
            plan_local_from_free_waypoints(
                xy,
                geom=self._path_geom,
                s_progress=float(self._planner_s(state=state, boat_xy=boat)),
                speed=max(0.5, speed),
                n_out=self.n_local_points,
                boat_xy=boat,
                densify=self.mpc_densify,
                sample_ds_m=self.mpc_sample_ds_m,
                smooth_window=self.mpc_smooth_window,
                max_yaw_rate=self.max_plan_yaw_rate,
            )
        )

    def _smc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._smc is None or self._integrator is None:
            return self._hold_rudder, self._hold_sail
        psi_d = self._local_heading_ref(state)
        self._smc.set_plant_context(
            np.asarray(state, dtype=float).ravel(),
            sim_module.environment,
            float(self._integrator.t),
        )
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
        cte = self._signed_cte_on_path(
            float(state[sim_module.POS_X]), float(state[sim_module.POS_Y])
        )
        rud = self._smc.control(
            psi_d,
            float(state[sim_module.YAW]),
            float(state[sim_module.YAW_RATE]),
            speed,
            float(state[sim_module.ROLL]),
            cross_track=float(cte),
        )
        return float(np.clip(rud, -self.max_rudder, self.max_rudder)), self._hold_sail

    def _mpc_commands(self, state: np.ndarray) -> tuple[float, float]:
        if self._uses_smc:
            return self._smc_commands(state)
        if self._local_traj is None or self._mpc is None:
            return self._hold_rudder, self._hold_sail
        speed = math.hypot(float(state[sim_module.VEL_X]), float(state[sim_module.VEL_Y]))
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
        if ok:
            rud = float(np.clip(rud, -self.max_rudder, self.max_rudder))
            sail = float(np.clip(sail, self.min_sail, self.max_sail))
            return rud, sail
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
        # Multi-path: pick a trajectory before the parent rebuilds episode state.
        if len(self.train_path_ids) > 1:
            new_id = int(self.np_random.choice(self.train_path_ids))
            if new_id != int(self.path_id):
                self.path_id = new_id
                self._load_trajectory()
        if int(getattr(self, "_mpc_path_id", -1)) != int(self.path_id):
            self._rebuild_inner()
        obs, info = super().reset(seed=seed, options=options)
        if self._smc is not None:
            self._smc.reset()
        self._smc_psi_d = None
        self._heading_offset = 0.0
        self._sim_step_count = 0
        self._decision_count = 0
        self._hold_rudder = 0.0
        self._hold_sail = float(self._prev_sail)
        self._applied_rudder = 0.0
        self._applied_sail = float(self._prev_sail)
        self._committed_sign = 0
        self._sign_hold_left = 0
        self._last_flip = False
        self._tack_side = 0
        self._tack_hold_steps = 0
        self._tack_cte_prev = 0.0
        self._rl_tack_side = 0
        self._tack_dwell_left = 0
        self._clear_maneuver()
        self._unlock_hold_left = 0
        self._force_follow_cached = True
        st = self._integrator.y
        self._update_plan(self.zero_action(), st)
        err = self._guidance_errors(st)
        obs = self._obs_full(st, err, 0.0, self._hold_sail)
        info.update(self._plan_info())
        info["upwind_alpha"] = self._upwind_alpha(float(err["ref_heading"]))
        info["upcoming_upwind"] = self._upcoming_upwind(st)
        info["tracking_healthy"] = bool(self._tracking_healthy(st, err))
        info["force_follow"] = bool(self._force_follow_cached)
        info["tack_side"] = int(self._tack_side)
        info["rudder_law"] = self.rudder_law
        return obs, info

    def _plan_info(self) -> dict:
        return {
            "plan_xy": None if self._plan_xy is None else self._plan_xy.copy(),
            "plan_lat": self._plan_lat.copy(),
            "mean_abs_lat": float(abs(math.degrees(self._heading_offset)))
            if self._uses_smc and self.smc_n_points <= 1
            else float(np.mean(np.abs(self._plan_lat))),
            "heading_offset_deg": float(math.degrees(self._heading_offset)),
            "committed_sign": int(self._committed_sign),
            "rl_tack_side": int(self._rl_tack_side),
            "maneuver": self._maneuver_name,
            "plan_smooth_pen": float(self._plan_smoothness_penalty()),
            "local_traj": None if self._local_traj is None else self._local_traj.copy(),
            "n_waypoints": self.n_waypoints,
        }

    def _plan_smoothness_penalty(self) -> float:
        """Penalize cramped waypoints and rapid direction changes in the plan."""
        xy = self._plan_xy
        if xy is None or len(xy) < 2:
            return 0.0
        pen = 0.0
        # Too-close consecutive points → cluttered / twitchy plan.
        for i in range(len(xy) - 1):
            d = math.hypot(float(xy[i + 1, 0] - xy[i, 0]), float(xy[i + 1, 1] - xy[i, 1]))
            if d < self.min_wp_spacing_m:
                pen += self.w_spacing * (self.min_wp_spacing_m - d) / self.min_wp_spacing_m
        # Large turn angle between successive legs (rapid heading change).
        if len(xy) >= 3:
            for i in range(len(xy) - 2):
                v1x = float(xy[i + 1, 0] - xy[i, 0])
                v1y = float(xy[i + 1, 1] - xy[i, 1])
                v2x = float(xy[i + 2, 0] - xy[i + 1, 0])
                v2y = float(xy[i + 2, 1] - xy[i + 1, 1])
                n1 = math.hypot(v1x, v1y)
                n2 = math.hypot(v2x, v2y)
                if n1 < 1e-3 or n2 < 1e-3:
                    continue
                cosang = (v1x * v2x + v1y * v2y) / (n1 * n2)
                cosang = float(np.clip(cosang, -1.0, 1.0))
                turn = abs(math.acos(cosang))  # 0 = straight, pi = reverse
                # Tolerate gentle bends; punish sharp zig-zags (> ~50°).
                excess = max(0.0, turn - math.radians(50.0))
                pen += self.w_turn * (excess / math.pi)
        return float(pen)

    def step(self, action):
        assert self._integrator is not None
        self._update_plan(action, self._integrator.y)
        self._decision_count += 1

        mean_lat = float(np.mean(np.abs(self._plan_lat)))
        cmd_mag = self._command_mag()
        flip_pen = self.w_sign_flip if self._last_flip else 0.0
        smooth_pen = self._plan_smoothness_penalty()
        reward_sum = -(flip_pen + smooth_pen)
        self._episode_return -= flip_pen + smooth_pen
        err = self._guidance_errors(self._integrator.y)
        terminated = False
        truncated = False
        xs, ys = [], []
        rudder_cmds, rudder_meas = [], []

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
            rudder_cmds.append(float(applied_rudder))
            if sim_module.actor_dynamics:
                rudder_meas.append(float(st[sim_module.RUDDER_STATE]))
            else:
                rudder_meas.append(float(applied_rudder))

            upwind = self._effective_upwind(st, err)
            healthy = self._tracking_healthy(st, err)
            # Soft CTE when corridor is intentional (upwind now *or* upcoming).
            allow_corridor = (upwind > self.follow_upwind_gate) or (not healthy)
            if self._uses_smc:
                cte_scale = 1.0 - 0.85 * float(allow_corridor) * cmd_mag
            else:
                cte_scale = 1.0 - 0.85 * float(allow_corridor) * min(
                    1.0, mean_lat / max(self.max_lat_m, 1.0)
                )
            speed = float(err["speed"])
            # Movement reward: path progress + raw speed (discourage stall / spin).
            r = 1.3 * float(err["ds_forward"])
            r += self.w_move * min(speed, HULL_SPEED)
            # Soft min-speed barrier: quadratic hinge below min_speed (kills initial stall-spin).
            if speed < self.min_speed_mps:
                gap = (self.min_speed_mps - speed) / max(self.min_speed_mps, 1e-3)
                r -= self.w_stall * (gap ** 2)
                # Extra hit when almost stopped but still yawing hard (classic pirouette).
                yaw_rate = abs(float(st[sim_module.YAW_RATE]))
                if yaw_rate > 0.35:
                    r -= 0.5 * self.w_stall * yaw_rate
            r -= self.w_cte * cte_scale * float(err["cross_track"])
            vmg = min(speed, HULL_SPEED) * math.cos(float(err["heading_err"]))
            r += self.w_vmg * upwind * max(vmg, 0.0)
            # Follow prior only when tracking is healthy on reach/run.
            if healthy:
                r -= self.w_lat * (1.0 - upwind) * cmd_mag
            elif not self._uses_smc and (
                float(err.get("s_progress", 0.0)) > 20.0
                or abs(float(err.get("cross_track", 0.0))) > 12.0
            ):
                # Stuck / corner after leaving the start: reward a usable corridor.
                band = abs(mean_lat - self.corridor_lat_m) / max(self.max_lat_m, 1.0)
                r += self.w_corridor * max(0.0, 1.0 - band)
            if self._uses_smc:
                if (not healthy) and upwind > self.follow_upwind_gate:
                    r += self.w_corridor * upwind * min(1.0, cmd_mag / 0.45)
            elif upwind > self.follow_upwind_gate:
                band = abs(mean_lat - self.corridor_lat_m) / max(self.max_lat_m, 1.0)
                r += self.w_corridor * upwind * max(0.0, 1.0 - band)
            if err.get("checkpoint_captured"):
                r += 12.0

            tw = sim_module.environment[sim_module.TRUE_WIND]
            twa = wrap_pi(float(st[sim_module.YAW]) - (float(tw.direction) + math.pi))
            if abs(twa) < NOGO_HALF:
                r -= 0.45 * (NOGO_HALF - abs(twa))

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
        obs = self._obs_full(
            self._integrator.y, err, self._applied_rudder, self._applied_sail
        )
        tw = sim_module.environment[sim_module.TRUE_WIND]
        info = {
            "cross_track": err["cross_track"],
            "heading_err": err["heading_err"],
            "speed": err["speed"],
            "ds_forward": err["ds_forward"],
            "s_progress": err["s_progress"],
            "lap_progress": self._lap_progress_from_err(err),
            "checkpoints_captured": int(err.get("checkpoints_captured", 0)),
            "episode_return": self._episode_return,
            "xs": xs,
            "ys": ys,
            "rudder_cmds": rudder_cmds,
            "rudder_meas": rudder_meas,
            "wind_direction_deg": float(math.degrees(tw.direction)),
            "upwind_alpha": self._upwind_alpha(float(err["ref_heading"])),
            "upcoming_upwind": self._upcoming_upwind(self._integrator.y),
            "tracking_healthy": bool(self._tracking_healthy(self._integrator.y, err)),
            "force_follow": bool(self._force_follow_cached),
            "tack_side": int(self._tack_side),
            "rudder_law": self.rudder_law,
            **self._plan_info(),
        }
        return obs, float(reward_sum), terminated, truncated, info
