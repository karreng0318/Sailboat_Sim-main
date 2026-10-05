"""
Explicit PID heading controller for the standalone linear sailboat simulation.

Separate from ``heading_controller.heading_controller`` (LQR-based gains) so the
linear plant can be driven with simple tunable PID gains without MPC.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _wrap_angle(e: float) -> float:
    while e > math.pi:
        e -= 2.0 * math.pi
    while e < -math.pi:
        e += 2.0 * math.pi
    return e


class LinearHeadingPID:
    """
    Discrete-time PID on heading error with optional drift feedforward and rudder saturation.

    Rudder command is a **direct** angle [rad] written to ``environment[RUDDER_ANGLE]``;
    it is not the same physical scaling as ``heading_controller`` (which uses hull scaling).
    The computed PID output is **negated** before return so the sign matches the simulator’s
    rudder convention (port/starboard vs yaw moment).
    """

    def __init__(
        self,
        sample_time: float,
        kp: float = 1,
        ki: float = 0.15,
        kd: float = 0.05,
        max_rudder: float = 85.0 * math.pi / 180.0,
        integral_limit: float = 0.4,
    ):
        self.sample_time = float(sample_time)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.max_rudder = float(max_rudder)
        self.integral_limit = float(integral_limit)
        self._i_term = 0.0

    def reset(self) -> None:
        self._i_term = 0.0

    def rudder_command(
        self,
        ref_heading: float,
        yaw: float,
        yaw_rate: float,
        speed: float,
        roll: float,
        drift_angle: float = 0.0,
    ) -> float:
        # All gains zero => no rudder torque; skip integral so _i_term does not drift unused.
        if abs(self.kp) < 1e-15 and abs(self.ki) < 1e-15 and abs(self.kd) < 1e-15:
            return 0.0

        err = _wrap_angle(ref_heading - yaw)
        # reduce integral windup from leeway (same idea as heading_controller drift term)
        err_i = err - drift_angle
        if abs(self.ki) >= 1e-15:
            self._i_term += self.sample_time * err_i
            self._i_term = float(np.clip(self._i_term, -self.integral_limit, self.integral_limit))

        u = self.kp * err + self.ki * self._i_term - self.kd * yaw_rate
        u = float(np.clip(u, -self.max_rudder, self.max_rudder))
        return -u


class LinearSailPI:
    """
    Discrete-time PI on sail **angle** error: tracks ``ref_sail`` with measured ``sail_angle``
    (e.g. ``x[SAIL_STATE]``). Command is a desired sail angle [rad] for the first-order sail
    actuator in the linear plant.

    Separate from ``LinearHeadingPID`` so heading (rudder) and sail can be tuned independently.
    """

    def __init__(
        self,
        sample_time: float,
        kp: float = 1.2,
        ki: float = 0.35,
        max_sail: float = math.pi,
        integral_limit: float = 2.0,
    ):
        self.sample_time = float(sample_time)
        self.kp = float(kp)
        self.ki = float(ki)
        self.max_sail = float(max_sail)
        self.integral_limit = float(integral_limit)
        self._i_term = 0.0

    def reset(self) -> None:
        self._i_term = 0.0

    def sail_command(self, ref_sail: float, measured_sail: float) -> float:
        """``measured_sail`` is current sail state (rad), e.g. from ``x[SAIL_STATE, i]``."""
        if abs(self.kp) < 1e-15 and abs(self.ki) < 1e-15:
            return float(np.clip(ref_sail, -self.max_sail, self.max_sail))

        err = float(ref_sail - measured_sail)
        if abs(self.ki) >= 1e-15:
            self._i_term += self.sample_time * err
            self._i_term = float(np.clip(self._i_term, -self.integral_limit, self.integral_limit))

        u = self.kp * err + self.ki * self._i_term
        return float(np.clip(u, -self.max_sail, self.max_sail))


class SailRefVxMatchWind:
    """
    Outer reference for ``LinearSailPI`` / sail SMC: target **body forward speed** ``Vx`` ≈
    **reference speed** (default true wind speed ``wind.strength``, or ``reference_forward_speed``).

    Maps speed error to a **reference sail angle** [rad] via discrete PI. ``speed_error`` chooses the
    sign of the error fed to the PI (and the sign of the bias correction) so the loop still drives
    ``Vx`` toward ``v_ref``.
    """

    def __init__(
        self,
        sample_time: float,
        kp: float = 0.12,
        ki: float = 0.015,
        sail_angle_bias: float = 48.0 * math.pi / 180.0,
        integral_limit: float = 25.0,
        min_sail: float = 0.05,
        max_sail: float = 0.98 * math.pi,
        reference_forward_speed: Optional[float] = None,
        speed_error: str = 'wind_minus_vx',
    ):
        self.sample_time = float(sample_time)
        self.kp = float(kp)
        self.ki = float(ki)
        self.sail_angle_bias = float(sail_angle_bias)
        self.integral_limit = float(integral_limit)
        self.min_sail = float(min_sail)
        self.max_sail = float(max_sail)
        self.reference_forward_speed = (
            None if reference_forward_speed is None else float(reference_forward_speed)
        )
        se = str(speed_error).lower().replace('-', '_')
        if se in ('vx_minus_wind', 'vx_minus_ref'):
            self._vx_minus_ref = True
        elif se in ('wind_minus_vx', 'ref_minus_vx'):
            self._vx_minus_ref = False
        else:
            raise ValueError(
                "speed_error must be 'wind_minus_vx' or 'vx_minus_wind' (aliases: ref_minus_vx, vx_minus_ref)"
            )
        self._i_term = 0.0

    def reset(self) -> None:
        self._i_term = 0.0

    def reference_sail_angle(self, wind_speed: float, vel_x_body: float) -> float:
        """Return reference sail angle [rad] from speed error vs ``v_ref`` (m/s).

        ``v_ref`` is ``reference_forward_speed`` if set, else ``wind_speed``.

        * ``wind_minus_vx`` (default): ``e = v_ref - vel_x_body``; ``ref = bias + kp*e + ki*∫e``.
        * ``vx_minus_wind``: ``e = vel_x_body - v_ref``; ``ref = bias - (kp*e + ki*∫e)`` so low ``Vx``
          still increases reference sail angle when ``kp, ki > 0``.
        """
        v_ref = (
            float(self.reference_forward_speed)
            if self.reference_forward_speed is not None
            else float(wind_speed)
        )
        vx = float(vel_x_body)
        if self._vx_minus_ref:
            e = vx - v_ref
        else:
            e = v_ref - vx
        if abs(self.ki) >= 1e-15:
            self._i_term += self.sample_time * e
            self._i_term = float(np.clip(self._i_term, -self.integral_limit, self.integral_limit))
        delta = self.kp * e + self.ki * self._i_term
        if self._vx_minus_ref:
            ref = self.sail_angle_bias - delta
        else:
            ref = self.sail_angle_bias + delta
        return float(np.clip(ref, self.min_sail, self.max_sail))
