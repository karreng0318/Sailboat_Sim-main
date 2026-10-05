"""
Model-reference adaptive heading controller for the **full nonlinear** sailboat only.

Use with ``run.py`` / ``scenario_1`` (``simulation.solve``). Do **not** use with the linear
standalone pipeline (``run_linear``, YAML LTI matrix plant)—that path uses
``LinearHeadingPID`` instead.

The plant is the full ``simulation.solve`` dynamics; rudder torque is commanded through
``environment[RUDDER_ANGLE]`` each outer step (same path as ``heading_controller``).

**Control law** matches ``heading_controller``: waypoint error ``wrap(psi_ref - psi)``, same
``phi = [e, integral, -yaw_rate]``, same ``factor2`` scaling. **Initial** ``theta`` is the
Riccati PI+D gains from ``calculate_controller_params``.

**Reference model** tracks the waypoint in parallel; **model-following error**
``e_m = wrap(psi_rm - psi)`` drives MIT adaptation ``theta_dot = -gamma * e_m * phi`` (not
saturated).

Interface matches ``heading_controller.heading_controller``: ``control(...)`` and optional
``calculate_controller_params(...)`` for nominal natural frequency from ``yaw_timeconstant``.
"""

from __future__ import annotations

import os

import numpy as np
import yaml
from numpy import cos, diag, ones, pi, sign
from scipy.linalg import solve_continuous_are

_config_path = os.path.join(os.path.dirname(__file__), 'sim_params_config.yaml')
with open(_config_path, 'r') as sim_params:
    _param_dict = yaml.load(sim_params, Loader=yaml.SafeLoader)

DISTANCE_COG_RUDDER = _param_dict['boat']['distance_cog_rudder']
MOI_Z = _param_dict['boat']['moi_z']
RUDDER_BLADE_AREA = _param_dict['boat']['rudder']['area']
WATER_DENSITY = _param_dict['environment']['water_density']
YAW_TIMECONSTANT = _param_dict['boat']['yaw_timeconstant']


def _wrap_angle(e: float) -> float:
    while e > pi:
        e -= 2.0 * pi
    while e < -pi:
        e += 2.0 * pi
    return e


class MRACHeadingController:
    """
    MRAC for heading: reference model trajectory ``psi_rm``; adaptive [Kp, Ki, Kd]-like gains.
    """

    def __init__(
        self,
        sample_time: float,
        speed_adaption: float = 0.3,
        max_rudder_angle: float = 75.0 / 180.0 * pi,
        factor: float | None = None,
        omega_n: float = 0.35,
        zeta: float = 0.9,
        gamma_adapt: float = 0.08,
        theta_min: np.ndarray | None = None,
        theta_max: np.ndarray | None = None,
    ):
        self.sample_time = float(sample_time)
        self.speed_adaption = float(speed_adaption)
        self.max_rudder_angle = float(max_rudder_angle)
        if factor is None:
            self.factor = DISTANCE_COG_RUDDER * RUDDER_BLADE_AREA * pi * WATER_DENSITY / MOI_Z
        else:
            self.factor = float(factor)

        self.omega_n = float(omega_n)
        self.zeta = float(zeta)
        self.gamma_adapt = float(gamma_adapt)

        # Filled by calculate_controller_params from the same Riccati problem as heading_controller
        self.theta = np.array([0.05, 0.01, 0.009], dtype=float)
        if theta_min is None:
            self.theta_min = np.array([1e-4, 0.0, 0.0], dtype=float)
        else:
            self.theta_min = np.asarray(theta_min, dtype=float)
        if theta_max is None:
            self.theta_max = np.array([2.0, 0.5, 0.5], dtype=float)
        else:
            self.theta_max = np.asarray(theta_max, dtype=float)

        self.summed_error = 0.0
        self.filtered_drift = 0.0
        self.psi_rm: float | None = None
        self.r_rm = 0.0

    def reset(self) -> None:
        self.summed_error = 0.0
        self.psi_rm = None
        self.r_rm = 0.0

    def calculate_controller_params(
        self,
        yaw_time_constant: float | None = None,
        store: bool = True,
        Q=None,
        r=None,
    ):
        """Match ``heading_controller``: Riccati gains as initial ``theta``, plus ref. model ``omega_n``."""
        if yaw_time_constant is None:
            tau = float(YAW_TIMECONSTANT)
        else:
            tau = float(yaw_time_constant)
        tau = max(tau, 0.5)
        if store:
            self.omega_n = float(1.0 / tau)

        if yaw_time_constant is None:
            try:
                yaw_time_constant = YAW_TIMECONSTANT
            except Exception:
                yaw_time_constant = tau

        A = np.array(
            [[0.0, 1.0, 0.0], [0.0, -1.0 / float(yaw_time_constant), 0.0], [-1.0, 0.0, 0.0]]
        )
        B = np.array([0.0, 1.0, 1.0])
        if Q is None:
            Q = diag([1e-1, 10.0, 0.3])
            r = ones((1, 1)) * 90.0
        P = solve_continuous_are(A, B[:, None], Q, r)
        K = np.sum(B[None, :] * P, axis=1) / r[0, 0]
        # Same as heading_controller: KP, KI, KD
        kp, kd, ki_from_k = float(K[0]), float(K[1]), float(K[2])
        ki = -ki_from_k
        if store:
            self.theta = np.array([kp, ki, kd], dtype=float)

        return [kp, ki, kd]

    def control(self, desired_heading: float, heading: float, yaw_rate: float, speed: float, roll: float, drift_angle: float = 0.0) -> float:
        # Waypoint error — same objective as ``heading_controller`` (not only reference-model error).
        heading_error = _wrap_angle(desired_heading - heading)

        if self.psi_rm is None:
            self.psi_rm = float(heading)
            self.r_rm = float(yaw_rate)

        dt = self.sample_time
        # Reference model (desired closed-loop heading dynamics); used for adaptation signal only.
        err_ref = _wrap_angle(desired_heading - self.psi_rm)
        r_dot = (self.omega_n**2) * err_ref - 2.0 * self.zeta * self.omega_n * self.r_rm
        self.r_rm += dt * r_dot
        self.psi_rm += dt * self.r_rm
        self.psi_rm = _wrap_angle(self.psi_rm)

        # Integral on waypoint error (matches Riccati).
        self.summed_error += dt * (heading_error - drift_angle)

        if speed < self.speed_adaption:
            speed = self.speed_adaption
        factor2 = -1.0 / self.factor / speed**2 / cos(roll)

        phi = np.array([heading_error, self.summed_error, -yaw_rate], dtype=float)
        u_inner = float(np.dot(self.theta, phi))
        rudder_angle = factor2 * u_inner

        # Model-following error (reference vs plant) drives parameter update.
        e_m = _wrap_angle(self.psi_rm - heading)

        if abs(rudder_angle) > self.max_rudder_angle:
            rudder_angle = float(sign(rudder_angle) * self.max_rudder_angle)
            if abs(self.theta[1]) > 1e-9:
                self.summed_error = (rudder_angle / factor2 - (self.theta[0] * heading_error - self.theta[2] * yaw_rate)) / self.theta[1]
        else:
            # MIT-style: d(theta)/dt = -gamma * e_m * phi (stabilizing for common relative-degree-1 forms).
            self.theta = self.theta - dt * (self.gamma_adapt * e_m * phi)
            self.theta = np.clip(self.theta, self.theta_min, self.theta_max)

        return float(rudder_angle)
