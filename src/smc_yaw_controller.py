"""
Sliding-mode controllers for the **full nonlinear** plant (``simulation.solve``).

* ``YawSMC`` — second-order surface on heading; rudder from hull yaw dynamics
  :math:`\\dot r = f_r + g_r \\delta_r` with rudder force linear in angle.
* ``SailSMC`` — first-order surface on sail angle vs wind-based reference; assumes actuator
  :math:`\\dot\\sigma = k_{\\mathrm{act}}(u-\\sigma)` matching ``solve`` (``SAIL_ACTUATOR_K_ACT``).

``YawSMC``: call ``set_plant_context(boat, environment, time)`` each step before ``control``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from simulation import (
    DISTANCE_COG_KEEL_MIDDLE,
    DISTANCE_COG_KEEL_PRESSURE_POINT,
    DISTANCE_COG_RUDDER,
    DISTANCE_COG_SAIL_PRESSURE_POINT,
    DISTANCE_MAST_SAIL_PRESSURE_POINT,
    MOI_Z,
    PITCH,
    PITCH_RATE,
    POS_X,
    POS_Y,
    POS_Z,
    ROLL,
    ROLL_RATE,
    RUDDER_BLADE_AREA,
    RUDDER_STATE,
    SAIL_ANGLE,
    SAIL_STATE,
    TRUE_WIND,
    VEL_X,
    VEL_Y,
    VEL_Z,
    WATER_CURRENT,
    WAVE,
    YAW,
    YAW_RATE,
    WATER_DENSITY,
    actor_dynamics,
    calculate_apparent_wind,
    calculate_damping,
    calculate_hydrostatic_force,
    calculate_lateral_force,
    calculate_sail_force,
    calculate_wave_influence,
    sqrt,
    sin,
)


def _wrap_pi(e: float) -> float:
    while e > math.pi:
        e -= 2.0 * math.pi
    while e < -math.pi:
        e += 2.0 * math.pi
    return e


def _sat(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


def compute_yaw_fr_gr(boat: np.ndarray, env: list, time: float, speed_floor: float) -> tuple[float, float]:
    """
    Yaw acceleration split: ``r_dot = fr + gr * rudder_angle`` with rudder F_y linear in angle.

    ``gr`` uses ``speed_eff = max(||v_rel||, speed_floor)`` so it stays bounded away from zero when
    requested (still negative for positive ``speed_eff``).
    """
    pos_x = float(boat[POS_X])
    pos_y = float(boat[POS_Y])
    pos_z = float(boat[POS_Z])
    roll = float(boat[ROLL])
    pitch = float(boat[PITCH])
    yaw = float(boat[YAW])
    vel_x = float(boat[VEL_X])
    vel_y = float(boat[VEL_Y])
    vel_z = float(boat[VEL_Z])
    roll_rate = float(boat[ROLL_RATE])
    pitch_rate = float(boat[PITCH_RATE])
    yaw_rate = float(boat[YAW_RATE])

    if actor_dynamics:
        sail_angle = float(boat[SAIL_STATE])
    else:
        sail_angle = float(env[SAIL_ANGLE])

    water_current = env[WATER_CURRENT]
    vel_x_rel = vel_x - float(water_current.x)
    vel_y_rel = vel_y - float(water_current.y)
    speed = float(sqrt(vel_x_rel**2 + vel_y_rel**2))
    speed_eff = max(speed, float(speed_floor))

    wave = env[WAVE]
    true_wind = env[TRUE_WIND]
    wave_influence = calculate_wave_influence(pos_x, pos_y, yaw, wave, time)
    apparent_wind = calculate_apparent_wind(yaw, vel_x_rel, vel_y_rel, true_wind, roll)
    true_sail_angle = float(np.sign(apparent_wind.angle) * abs(sail_angle))

    damping = calculate_damping(vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate)
    hydrostatic_force, x_hs, y_hs = calculate_hydrostatic_force(pos_z, roll, pitch, wave_influence)
    lateral_force, lateral_separation = calculate_lateral_force(vel_x_rel, vel_y_rel, roll, speed)
    sail_force = calculate_sail_force(roll, apparent_wind, true_sail_angle)

    n_yaw = (
        float(damping.yaw)
        + float(sail_force.y) * DISTANCE_COG_SAIL_PRESSURE_POINT
        + float(sail_force.x) * sin(true_sail_angle) * DISTANCE_MAST_SAIL_PRESSURE_POINT
        + float(lateral_force.y)
        * (
            DISTANCE_COG_KEEL_PRESSURE_POINT * (1.0 - lateral_separation)
            + DISTANCE_COG_KEEL_MIDDLE * lateral_separation
        )
    )
    fr = n_yaw / MOI_Z

    pressure = 0.5 * WATER_DENSITY * speed_eff**2
    d_fy_d_delta = 2.0 * math.pi * pressure * RUDDER_BLADE_AREA
    gr = -(d_fy_d_delta * DISTANCE_COG_RUDDER) / MOI_Z
    return fr, gr


class YawSMC:
    def __init__(
        self,
        sample_time: float,
        lambda_psi: float = 0.00005,
        k_psi: float = 1000,
        phi_psi: float = 0.12,
        speed_floor: float = 0.35,
        g_abs_floor: Optional[float] = None,
        max_rudder_angle: float = 35.0 * math.pi / 180.0,
        consistent_surface: bool = False,
        max_heading_rate: float = math.radians(15.0),
        spin_speed: float = 0.90,
        min_turn_radius_m: float = 8.0,
        max_rudder_rate: float = math.radians(30.0),
        ff_gain: float = 1.0,
        cascade: bool = False,
        lambda_y: float = 0.015,
        max_yaw_rate_cmd: float = 0.45,
    ):
        self.sample_time = float(sample_time)
        self.lambda_psi = float(lambda_psi)
        self.k_psi = float(k_psi)
        self.phi_psi = float(phi_psi) if float(phi_psi) > 1e-9 else 1e-9
        self.consistent_surface = bool(consistent_surface)
        self.max_heading_rate = float(max_heading_rate)
        self.spin_speed = float(max(0.2, spin_speed))
        self.min_turn_radius_m = float(max(2.0, min_turn_radius_m))
        # Loose command slew. The plant already caps the rudder at π/30 rad/s.
        self.max_rudder_rate = float(max(0.05, max_rudder_rate))
        # Scale on the model inversion (ψ̈d − fr)/gr. 1 = full FF+SMC (old law),
        # 0 = feedback SMC only.
        self.ff_gain = float(np.clip(ff_gain, 0.0, 2.0))
        # Cascaded second-order path SMC:
        #   e_y, e_ψ → r_d → yaw-rate surface s = r_d − r.
        self.cascade = bool(cascade)
        self.lambda_y = float(max(0.0, lambda_y))
        self.max_yaw_rate_cmd = float(max(0.05, max_yaw_rate_cmd))
        self._slew_u = 0.0
        self.speed_floor = float(speed_floor)
        if g_abs_floor is None:
            pressure = 0.5 * WATER_DENSITY * self.speed_floor**2
            d_fy = 2.0 * math.pi * pressure * RUDDER_BLADE_AREA
            self.g_abs_floor = abs(-(d_fy * DISTANCE_COG_RUDDER) / MOI_Z)
        else:
            self.g_abs_floor = float(g_abs_floor)
        self.max_rudder_angle = float(max_rudder_angle)

        self._boat: Optional[np.ndarray] = None
        self._env: Optional[list] = None
        self._time: float = 0.0
        self._prev_psi_d: Optional[float] = None
        self._prev_psi_dot_d: float = 0.0
        self._prev_e_y: Optional[float] = None

    def reset(self) -> None:
        self._prev_psi_d = None
        self._prev_psi_dot_d = 0.0
        self._prev_e_y = None
        self._slew_u = 0.0
        self._boat = None
        self._env = None
        self._time = 0.0

    def _slew_rudder(self, u: float) -> float:
        """Limit |dδ/dt|. Other clips (angle, turn radius) stay upstream."""
        prev = float(self._slew_u)
        step = self.max_rudder_rate * self.sample_time
        u = prev + float(np.clip(float(u) - prev, -step, step))
        u = float(np.clip(u, -self.max_rudder_angle, self.max_rudder_angle))
        self._slew_u = u
        return u

    def set_plant_context(self, boat: np.ndarray, env: list[Any], time: float) -> None:
        self._boat = np.asarray(boat, dtype=float).ravel()
        self._env = env
        self._time = float(time)

    def calculate_controller_params(self, yaw_time_constant=None, store=True, Q=None, r=None):
        """No-op for API compatibility with ``heading_controller``."""
        return None

    def _clip_rudder(self, u: float, speed_ms: float, yaw_rate: float) -> float:
        """Cap rudder angle. Low-speed softness is applied by the caller."""
        del speed_ms, yaw_rate
        return float(np.clip(u, -self.max_rudder_angle, self.max_rudder_angle))

    def _ff_smc_rudder(
        self,
        g_eff: float,
        accel_ref: float,
        fr: float,
        e_dot: float,
        s: float,
        *,
        heading_surface: bool,
    ) -> float:
        """δ = α_ff · (accel_ref − fr)/gr + SMC term on surface ``s``."""
        inv = 1.0 / g_eff
        u_ff = inv * (float(accel_ref) - float(fr))
        if heading_surface and not self.consistent_surface:
            u_smc = inv * (
                -self.lambda_psi * float(e_dot)
                - self.k_psi * _sat(float(s) / self.phi_psi)
            )
        elif heading_surface:
            u_smc = inv * (
                self.lambda_psi * float(e_dot)
                + self.k_psi * _sat(float(s) / self.phi_psi)
            )
        else:
            # Cascaded yaw-rate surface: reaching term only (r_d already has λ terms).
            u_smc = inv * (self.k_psi * _sat(float(s) / self.phi_psi))
        return float(self.ff_gain) * u_ff + u_smc

    def _slew_heading_ref(self, desired_heading: float) -> tuple[float, float, float]:
        """Return slewed (ψd, ψ̇d, ψ̈d) and update internal reference memory."""
        psi_d = float(desired_heading)
        dt = self.sample_time
        if self._prev_psi_d is not None and self.max_heading_rate > 0.0:
            step = _wrap_pi(psi_d - self._prev_psi_d)
            max_step = self.max_heading_rate * dt
            psi_d = _wrap_pi(self._prev_psi_d + float(np.clip(step, -max_step, max_step)))
        if self._prev_psi_d is None:
            psi_dot_d = 0.0
            psi_ddot_d = 0.0
        else:
            d_ref = _wrap_pi(psi_d - self._prev_psi_d)
            psi_dot_d = float(np.clip(d_ref / dt, -self.max_heading_rate, self.max_heading_rate))
            psi_ddot_d = float(np.clip((psi_dot_d - self._prev_psi_dot_d) / dt, -0.6, 0.6))
        self._prev_psi_d = psi_d
        self._prev_psi_dot_d = psi_dot_d
        return psi_d, psi_dot_d, psi_ddot_d

    def _cascade_rate_ref(
        self,
        psi_dot_d: float,
        psi_ddot_d: float,
        e_psi: float,
        e_dot: float,
        e_y: float,
    ) -> tuple[float, float, float]:
        """e_y, e_ψ → r_d, ṙ_d and yaw-rate surface value vs measured ``r`` later."""
        dt = max(self.sample_time, 1e-6)
        if self._prev_e_y is None:
            e_y_dot = 0.0
        else:
            e_y_dot = float(np.clip((float(e_y) - float(self._prev_e_y)) / dt, -5.0, 5.0))
        self._prev_e_y = float(e_y)
        # +CTE (left of path) → negative yaw-rate command (turn toward the path).
        r_d = float(psi_dot_d) + self.lambda_psi * float(e_psi) - self.lambda_y * float(e_y)
        r_d = float(np.clip(r_d, -self.max_yaw_rate_cmd, self.max_yaw_rate_cmd))
        r_d_dot = (
            float(psi_ddot_d)
            + self.lambda_psi * float(e_dot)
            - self.lambda_y * e_y_dot
        )
        r_d_dot = float(np.clip(r_d_dot, -0.8, 0.8))
        return r_d, r_d_dot, e_y_dot

    def control(
        self,
        desired_heading: float,
        heading: float,
        yaw_rate: float,
        speed: float,
        roll: float,
        drift_angle: float = 0.0,
        cross_track: float = 0.0,
    ) -> float:
        del roll, drift_angle  # context uses full state; signature matches other heading laws

        if self._boat is None or self._env is None:
            return 0.0

        # Prefer plant speed; the caller's ``speed`` may be a stale guidance value.
        vx = float(self._boat[VEL_X])
        vy = float(self._boat[VEL_Y])
        speed_ms = math.hypot(vx, vy)
        if not math.isfinite(speed_ms) or speed_ms < 0.0:
            speed_ms = float(speed) if math.isfinite(float(speed)) else 0.0

        psi = float(heading)
        r = float(yaw_rate)
        psi_d, psi_dot_d, psi_ddot_d = self._slew_heading_ref(desired_heading)
        e_psi = _wrap_pi(psi_d - psi)

        # Soft anti-spin: below spin_speed the rudder has little real authority.
        # Full 1/g_r inversion with a floored g_r invents a pirouette; hard δ=0
        # aborts tacks. Use a gentle P with speed-scaled saturation instead.
        if speed_ms < self.spin_speed:
            alpha = float(np.clip(speed_ms / max(self.spin_speed, 1e-3), 0.0, 1.0))
            delta_max = self.max_rudder_angle * max(0.20, alpha)
            u = 1.2 * e_psi
            return self._slew_rudder(
                self._clip_rudder(float(np.clip(u, -delta_max, delta_max)), speed_ms, r)
            )

        fr, gr = compute_yaw_fr_gr(self._boat, self._env, self._time, self.speed_floor)
        g_eff = gr
        if abs(g_eff) < self.g_abs_floor:
            g_eff = -self.g_abs_floor if gr <= 0.0 else self.g_abs_floor

        e_dot = psi_dot_d - r
        if self.cascade:
            r_d, r_d_dot, _ = self._cascade_rate_ref(
                psi_dot_d, psi_ddot_d, e_psi, e_dot, float(cross_track)
            )
            s = r_d - r
            u = self._ff_smc_rudder(
                g_eff, r_d_dot, fr, e_dot, s, heading_surface=False
            )
        else:
            if self.consistent_surface:
                s = e_dot + self.lambda_psi * e_psi
            else:
                e_dot = r - psi_dot_d
                s = e_dot + self.lambda_psi * e_psi
            u = self._ff_smc_rudder(
                g_eff, psi_ddot_d, fr, e_dot, s, heading_surface=True
            )
        return self._slew_rudder(self._clip_rudder(u, speed_ms, r))


# Must match ``simulation.solve`` actor sail dynamics: ``delta_sail = -k_act * (sail - ref)`` →
# :math:`\dot\sigma = k_{\mathrm{act}}(u-\sigma)`.
SAIL_ACTUATOR_K_ACT = 0.1


class SailSMC:
    """
    First-order sliding-mode sail **reference** command for the full nonlinear plant.

    Nominal actuator: :math:`\\dot\\sigma = k_{\\mathrm{act}}(u-\\sigma)` with fixed
    ``k_act`` matching ``simulation.solve``. Tracking :math:`\\sigma_d` (e.g. wind-based
    ``sail_angle``): surface :math:`s = \\mathrm{wrap}(\\sigma_d-\\sigma)`, law
    :math:`u = \\sigma + \\frac{1}{k_{\\mathrm{act}}}\\bigl(\\dot\\sigma_d + k\\,
    \\mathrm{sat}(s/\\phi)\\bigr)`.
    """

    def __init__(
        self,
        sample_time: float,
        k_act: float = SAIL_ACTUATOR_K_ACT,
        k_reach: float = 0.06,
        phi: float = 0.15,
        max_sail: float = 0.98 * math.pi,
    ):
        self.sample_time = float(sample_time)
        self.k_act = float(k_act) if float(k_act) > 1e-9 else SAIL_ACTUATOR_K_ACT
        self.k_reach = float(k_reach)
        self.phi = float(phi) if float(phi) > 1e-9 else 1e-9
        self.max_sail = float(max_sail)
        self._prev_ref: Optional[float] = None

    def reset(self) -> None:
        self._prev_ref = None

    def sail_command(self, ref_sail: float, measured_sail: float) -> float:
        ref = float(ref_sail)
        sig = float(measured_sail)
        dt = self.sample_time
        if self._prev_ref is None:
            sig_dot_ref = 0.0
        else:
            sig_dot_ref = _wrap_pi(ref - self._prev_ref) / dt
        self._prev_ref = ref

        e = _wrap_pi(ref - sig)
        u = sig + (1.0 / self.k_act) * (sig_dot_ref + self.k_reach * _sat(e / self.phi))
        return float(np.clip(u, -self.max_sail, self.max_sail))


class EventTriggeredYawSMC(YawSMC):
    """Yaw SMC that only recomputes the rudder when an event fires.

    Event: ``|s| > sigma`` or time since last update ``>= t_max`` (always update on
    the first call). Between events the previous rudder command is held — fewer
    actuator updates / less chatter than continuous SMC, with the same plant model.

    Below ``spin_speed`` the rudder is held at 0 (no inversion): a floored ``g_r``
    would otherwise invent a pirouette from rest, which is not physical.

    Reference derivatives are updated every step so the sliding variable stays consistent.
    """

    def __init__(
        self,
        sample_time: float,
        *,
        sigma: float = 0.08,
        t_max: float = 0.5,
        **kwargs,
    ):
        kwargs.setdefault("consistent_surface", True)
        super().__init__(sample_time, **kwargs)
        self.sigma = float(sigma)
        self.t_max = float(t_max)
        self._last_u = 0.0
        self._t_since_update = float("inf")
        self.n_updates = 0
        self.n_steps = 0

    def reset(self) -> None:
        super().reset()
        self.reset_event_stats()

    def reset_event_stats(self) -> None:
        self._last_u = 0.0
        self._t_since_update = float("inf")
        self.n_updates = 0
        self.n_steps = 0

    def control(
        self,
        desired_heading: float,
        heading: float,
        yaw_rate: float,
        speed: float,
        roll: float,
        drift_angle: float = 0.0,
        cross_track: float = 0.0,
    ) -> float:
        del roll, drift_angle
        self.n_steps += 1
        if not np.isfinite(self._t_since_update):
            self._t_since_update = self.sample_time
        else:
            self._t_since_update += self.sample_time

        if self._boat is None or self._env is None:
            return self._slew_rudder(float(self._last_u))

        speed_ms = float(speed)
        if self._boat is not None:
            vx = float(self._boat[VEL_X])
            vy = float(self._boat[VEL_Y])
            speed_ms = math.hypot(vx, vy)
        psi = float(heading)
        r = float(yaw_rate)
        # Peek-slew without committing until we know whether to update (use helpers).
        prev_psi = self._prev_psi_d
        prev_dot = self._prev_psi_dot_d
        prev_ey = self._prev_e_y
        psi_d, psi_dot_d, psi_ddot_d = self._slew_heading_ref(desired_heading)
        e_psi = _wrap_pi(psi_d - psi)

        if speed_ms < self.spin_speed:
            alpha = float(np.clip(speed_ms / max(self.spin_speed, 1e-3), 0.0, 1.0))
            delta_max = self.max_rudder_angle * max(0.20, alpha)
            self._last_u = self._clip_rudder(
                float(np.clip(1.2 * e_psi, -delta_max, delta_max)), speed_ms, r
            )
            self._t_since_update = 0.0
            self.n_updates += 1
            return self._slew_rudder(float(self._last_u))

        e_dot = psi_dot_d - r
        if self.cascade:
            r_d, r_d_dot, _ = self._cascade_rate_ref(
                psi_dot_d, psi_ddot_d, e_psi, e_dot, float(cross_track)
            )
            s = r_d - r
            accel_ref = r_d_dot
            heading_surface = False
        else:
            # Undo CTE memory write from cascade helper path (not used).
            self._prev_e_y = prev_ey
            if self.consistent_surface:
                s = e_dot + self.lambda_psi * e_psi
            else:
                e_dot = r - psi_dot_d
                s = e_dot + self.lambda_psi * e_psi
            accel_ref = psi_ddot_d
            heading_surface = True

        triggered = (
            self.n_updates == 0
            or abs(s) > self.sigma
            or self._t_since_update >= self.t_max
        )
        if triggered:
            fr, gr = compute_yaw_fr_gr(self._boat, self._env, self._time, self.speed_floor)
            g_eff = gr
            if abs(g_eff) < self.g_abs_floor:
                g_eff = -self.g_abs_floor if gr <= 0.0 else self.g_abs_floor
            u = self._ff_smc_rudder(
                g_eff, accel_ref, fr, e_dot, s, heading_surface=heading_surface
            )
            self._last_u = self._clip_rudder(u, speed_ms, r)
            self._t_since_update = 0.0
            self.n_updates += 1
        else:
            # Hold command: restore reference memory so held steps do not advance ψd/e_y.
            self._prev_psi_d = prev_psi
            self._prev_psi_dot_d = prev_dot
            self._prev_e_y = prev_ey

        return self._slew_rudder(float(self._last_u))

    @property
    def update_rate(self) -> float:
        if self.n_steps <= 0:
            return 0.0
        return float(self.n_updates) / float(self.n_steps)
