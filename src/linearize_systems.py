"""
Partially linearized sailboat dynamics (hybrid vector field) vs `simulation.solve`.

This file implements a **hybrid** continuous-time right-hand side :math:`\\dot{x} = f_{\\mathrm{hyb}}(t, x \\mid x^\\star, u^\\star)`.
The notation :math:`(\\cdot \\mid x^\\star, u^\\star)` means: some terms are **first-order
Taylor expansions** about a linearization point :math:`(x^\\star, u^\\star)`; other terms
are **identical** to the full nonlinear model evaluated at the **current** state :math:`x`.

State :math:`x \\in \\mathbb{R}^{14}` (with actor dynamics) matches `simulation.solve`:
positions, Euler angles, body velocities, angular rates, rudder angle, sail angle.
Inputs :math:`u = [\\delta_{\\mathrm{cmd}}, \\sigma_{\\mathrm{cmd}}]^\\top` enter via
`simulation.environment` (reference for the first-order actuators).

-----------------------------------------------------------------------------
1. What is linearized (about :math:`x^\\star`)
-----------------------------------------------------------------------------

**Trig (first-order Taylor).** For any angle :math:`\\alpha` (yaw :math:`\\psi`, roll
:math:`\\phi`, etc.):

.. math::

    \\sin(\\alpha) \\approx \\sin(\\alpha^\\star) + \\cos(\\alpha^\\star)(\\alpha - \\alpha^\\star),\\qquad
    \\cos(\\alpha) \\approx \\cos(\\alpha^\\star) - \\sin(\\alpha^\\star)(\\alpha - \\alpha^\\star).

Used in: global kinematics :math:`\\dot{x}_g, \\dot{y}_g`; Euler-rate kinematics
:math:`\\dot\\phi,\\dot\\theta,\\dot\\psi` relations; roll projections of forces;
mast lever term :math:`\\sin(\\sigma)`; true-wind rotation into body (see below).

**Apparent wind (hybrid).** True wind :math:`(W_x, W_y)` is rotated into body with the
**linearized** :math:`\\sin/\\cos` of :math:`\\psi` and :math:`\\phi` as above; then
:math:`v_{\\mathrm{app}}` is formed and :math:`\\mathrm{atan2}` / magnitude are applied
**nonlinearly** to the resulting components (same structure as `calculate_apparent_wind`).

**Rudder force.** With :math:`V = \\|v_{\\mathrm{rel}}\\|` water-relative speed and rudder
angle :math:`\\delta`, the nonlinear model has the form
:math:`F_{x,r} \\propto -\\delta^2 V^2`,
:math:`F_{y,r} \\propto V^2 \\delta`. We use the **first-order Taylor** of
:math:`(F_{x,r}, F_{y,r})` about :math:`(V^\\star, \\delta^\\star)` taken from :math:`x^\\star`.

**Sail aerodynamic force.** :math:`F_{\\mathrm{sail}}(\\phi, \\sigma, v_{\\mathrm{app}})` from
`calculate_sail_force` is linearized in **roll**, **effective sail angle**, and
**apparent-wind angle and speed** about the values implied by :math:`x^\\star` (finite
differences on the force vector for stability near zero wind).

-----------------------------------------------------------------------------
2. What stays the full nonlinear model at the **current** :math:`x`
-----------------------------------------------------------------------------

Evaluated with **current** :math:`x` (not :math:`x^\\star`): lateral/keel hydrodynamics,
linear damping, hydrostatics (including :math:`\\sin`, :math:`\\atan` terms there), wave
impedance, wave influence at time :math:`t`, Coriolis-like coupling terms that use
**current** rates, and **first-order** rudder/sail actuator dynamics (same as
`simulation.solve`).

-----------------------------------------------------------------------------
3. Consistency at the linearization point
-----------------------------------------------------------------------------

If :math:`x = x^\\star` and the environment matches the nonlinear run, then by construction
:math:`f_{\\mathrm{hyb}}(t, x^\\star \\mid x^\\star, u^\\star) = f_{\\mathrm{nl}}(t, x^\\star)`
(the hybrid RHS equals `simulation.solve`).

-----------------------------------------------------------------------------
4. Time integration in `integrate_partial_linear_trajectory`
-----------------------------------------------------------------------------

Explicit Euler:

.. math::

    x_{k+1} = x_k + \\Delta t\\, f_{\\mathrm{hyb}}(t_k, x_k \\mid x^\\star_k, u^\\star_k).

**`linearization_anchor='previous'`** (default in `run.py`): for :math:`k\\ge 1`,
:math:`x^\\star_k = x_{k-1}`, :math:`u^\\star_k = u_{k-1}` — successive linearization
so :math:`f_{\\mathrm{hyb}}` **need not** equal :math:`f_{\\mathrm{nl}}` at :math:`x_k`.

**`linearization_anchor='current'`**: :math:`x^\\star_k = x_k` — then
:math:`f_{\\mathrm{hyb}}(t_k, x_k \\mid x_k, u_k) = f_{\\mathrm{nl}}(t_k, x_k)`; the hybrid
track differs from nonlinear mainly by **Euler vs RK** and **environment/time** replay.

-----------------------------------------------------------------------------
5. Standalone linear run in `run.simulate` (``linear_standalone=True``)
-----------------------------------------------------------------------------

A second simulation can use the **same** ``simulate`` loop with ``linear_standalone=True``:
state is advanced with explicit Euler on ``solve_partial_linear`` (anchor ``x_k`` each step)
and a ``TimeOnlyIntegrator`` that only advances ``t``. Controllers (MPC, heading) should be
**separate instances** fed by this linear state's ``x``; ``environment`` is reset between
runs so wind/wave match the nonlinear scenario start.

-----------------------------------------------------------------------------
6. Coupled integration in `run.simulate` (``linear_relinearize_period``)
-----------------------------------------------------------------------------

When ``linear_relinearize_period`` is set (e.g. 2 s), ``simulate`` advances a second
state :math:`x_{\\mathrm{lin}}` **in the same loop** as the nonlinear integrator: same
gusts, wind, MPC/PI commands, and the same rudder/sail references that the nonlinear
ODE sees on each step. Between boundaries,
:math:`\\dot{x}_{\\mathrm{lin}} = f_{\\mathrm{hyb}}(t, x_{\\mathrm{lin}} \\mid x^\\star, u^\\star)`
with :math:`(x^\\star, u^\\star)` held fixed since the last resync. **On** each time
:math:`t \\ge kT` (:math:`k=1,2,\\ldots`), the code **snaps**
:math:`x_{\\mathrm{lin}} \\leftarrow x_{\\mathrm{nl}}` and sets
:math:`x^\\star \\leftarrow x_{\\mathrm{nl}}`, :math:`u^\\star` from applied rudder/sail,
so the linear trajectory **matches** the nonlinear simulation at every :math:`kT` and
does not drift unbounded between updates.

-----------------------------------------------------------------------------
7. Relation to `linearize_sailboat.linearize_sailboat_dynamics` and `lti_helpers`
-----------------------------------------------------------------------------

`linearize_sailboat_dynamics` forms **Jacobian matrices** :math:`A, B` by central
differences on :math:`f_{\\mathrm{hyb}}` (same hybrid field). **Do not** propagate with
:math:`x_{k+1}=(I+\\Delta t A)x_k+\\Delta t B u_k` in **absolute** coordinates unless you
mean a deviation model; use `lti_helpers.predict_trajectory_euler` only for **true LTI**
or **δx** semantics (see `lti_helpers` docstring).

The **8×8 toy** matrices in `lti_helpers.toy_sailboat_8state_matrices` are **not** derived
from this physics model; they are a standalone demo for `compare_systems.py`.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np

import simulation
from simulation import (
    POS_X,
    POS_Y,
    POS_Z,
    ROLL,
    PITCH,
    YAW,
    VEL_X,
    VEL_Y,
    VEL_Z,
    ROLL_RATE,
    PITCH_RATE,
    YAW_RATE,
    RUDDER_STATE,
    SAIL_STATE,
    SAIL_ANGLE,
    RUDDER_ANGLE,
    TRUE_WIND,
    WAVE,
    WATER_CURRENT,
    actor_dynamics,
    environment,
    ApparentWind,
    SailForce,
    calculate_apparent_wind,
    calculate_sail_force,
    calculate_rudder_force,
    calculate_lateral_force,
    calculate_wave_impedance,
    calculate_wave_influence,
    calculate_hydrostatic_force,
    calculate_damping,
    RudderForce,
    MASS,
    MOI_X,
    MOI_Y,
    MOI_Z,
    SAIL_PRESSURE_POINT_HEIGHT,
    DISTANCE_COG_RUDDER,
    DISTANCE_COG_SAIL_PRESSURE_POINT,
    DISTANCE_MAST_SAIL_PRESSURE_POINT,
    DISTANCE_COG_KEEL_PRESSURE_POINT,
    RUDDER_STRETCHING,
    WATER_DENSITY,
    RUDDER_BLADE_AREA,
    GRAVITY_FORCE,
)

DISTANCE_COG_KEEL_MIDDLE = simulation.DISTANCE_COG_KEEL_MIDDLE


def apply_control_to_environment(u: np.ndarray) -> None:
    """Match `linearize_sailboat.set_environment_from_inputs`: [rudder, sail] references."""
    environment[SAIL_ANGLE] = float(u[1])
    environment[RUDDER_ANGLE] = float(u[0])


def integrate_partial_linear_trajectory(
    x0: np.ndarray,
    u_sequence: np.ndarray,
    dt: float,
    n_steps: int,
    t_array: Optional[np.ndarray] = None,
    linearization_anchor: Literal["current", "previous"] = "previous",
) -> np.ndarray:
    """
    Explicit Euler integration of the partially linearized RHS.

    **linearization_anchor**

    - **'previous'** (default, meaningful hybrid): At step ``k``, evaluate
      ``solve_partial_linear(t[k], x_k, x_{k-1}, u_{k-1})`` for ``k >= 1``.
      Sail/rudder Jacobians and linearized trig are expanded about the **last** state,
      but forces and kinematics use the **current** state ``x_k``. This is successive
      linearization: the hybrid field **differs** from ``simulation.solve(0, x_k)``
      once the trajectory moves.

    - **'current'**: ``solve_partial_linear(t[k], x_k, x_k, u_k)``. At each step the
      anchor equals the state where the RHS is evaluated, so the hybrid RHS **matches**
      ``simulation.solve`` at that point (partial linearization has **no** effect);
      the trajectory differs from nonlinear sim only by **Euler vs RK** and by any
      environment/time mismatch.

    **t_array**: Simulation time at each index (length ``n_steps + 1`` or ``n_steps``).
    Passed to ``solve_partial_linear`` for wave influence. If omitted, uses ``k * dt``.

    **Environment**: Caller must set ``simulation.environment`` (wind, wave, …) to
    match the nonlinear run at each time if you need a fair comparison (e.g. replay
    gusts or restore nominal wind).
    """
    n_states = x0.shape[0]
    x_out = np.zeros((n_states, n_steps + 1))
    x_out[:, 0] = np.asarray(x0, dtype=float)

    if t_array is None:
        t_k = lambda k: float(k) * float(dt)
    else:
        ta = np.asarray(t_array, dtype=float)
        if ta.size < n_steps:
            raise ValueError("t_array must have length >= n_steps")
        t_k = lambda k: float(ta[k])

    for k in range(n_steps):
        apply_control_to_environment(u_sequence[:, k])
        time = t_k(k)

        if linearization_anchor == "current":
            x_eq = x_out[:, k]
            u_eq = u_sequence[:, k]
        else:
            # Successive linearization about the previous accepted state / input
            if k == 0:
                x_eq = x_out[:, 0]
                u_eq = u_sequence[:, 0]
            else:
                x_eq = x_out[:, k - 1]
                u_eq = u_sequence[:, k - 1]

        fk = solve_partial_linear(time, x_out[:, k], x_eq, u_eq)
        fk = np.nan_to_num(np.asarray(fk, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        x_next = x_out[:, k] + dt * fk
        x_next[VEL_X : VEL_Z + 1] = np.clip(x_next[VEL_X : VEL_Z + 1], -200.0, 200.0)
        x_next[ROLL : YAW + 1] = np.clip(x_next[ROLL : YAW + 1], -4.0 * math.pi, 4.0 * math.pi)
        x_out[:, k + 1] = x_next
    return x_out


def _sin_lin(a: float, a0: float) -> float:
    return math.sin(a0) + math.cos(a0) * (a - a0)


def _cos_lin(a: float, a0: float) -> float:
    return math.cos(a0) - math.sin(a0) * (a - a0)


def _linearized_rudder_force(
    speed: float,
    rudder_angle: float,
    speed0: float,
    rudder0: float,
) -> tuple[float, float]:
    """
    First-order Taylor of calculate_rudder_force around (speed0, rudder0).

    F_x = -k * rudder^2 * speed^2,  F_y = C * speed^2 * rudder  (C = 2*pi*...*A).
    """
    k = (4.0 * math.pi) / RUDDER_STRETCHING
    pfac = (WATER_DENSITY / 2.0) * RUDDER_BLADE_AREA
    # F_x = -k * rudder^2 * (pfac * speed^2)  —  pressure uses speed^2
    # F_y = 2*pi * pfac * speed^2 * rudder
    F0 = calculate_rudder_force(speed0, rudder0)
    fx0, fy0 = F0.x, F0.y

    s, d = speed, rudder_angle
    s0, d0 = speed0, rudder0

    dfx_ds = -k * (d0 * d0) * pfac * (2.0 * s0)
    dfx_dd = -k * pfac * (s0 * s0) * (2.0 * d0)
    dfy_ds = 2.0 * math.pi * pfac * rudder0 * (2.0 * s0)
    dfy_dd = 2.0 * math.pi * pfac * (s0 * s0)

    fx = fx0 + dfx_ds * (s - s0) + dfx_dd * (d - d0)
    fy = fy0 + dfy_ds * (s - s0) + dfy_dd * (d - d0)
    return fx, fy


def _apparent_wind_linear(
    yaw: float,
    vel_x: float,
    vel_y: float,
    true_wind,
    roll: float,
    yaw0: float,
    vx0: float,
    vy0: float,
    roll0: float,
) -> ApparentWind:
    """True-wind to body transform with cos/sin linearized about (yaw0, roll0)."""
    tw = true_wind
    transformed_x = tw.x * _cos_lin(yaw, yaw0) + tw.y * _sin_lin(yaw, yaw0) * _cos_lin(roll, roll0)
    transformed_y = tw.x * (-_sin_lin(yaw, yaw0)) + tw.y * _cos_lin(yaw, yaw0) * _cos_lin(roll, roll0)

    apparent_x = transformed_x - vel_x
    apparent_y = transformed_y - vel_y
    apparent_angle = math.atan2(-apparent_y, -apparent_x)
    apparent_speed = math.sqrt(apparent_x**2 + apparent_y**2)
    return ApparentWind(
        x=apparent_x,
        y=apparent_y,
        angle=apparent_angle,
        speed=apparent_speed,
    )


def _sail_force_linear(
    roll: float,
    wind: ApparentWind,
    true_sail_angle: float,
    roll0: float,
    sail0: float,
    wind0: ApparentWind,
    eps: float = 1e-5,
) -> SailForce:
    """
    First-order expansion of calculate_sail_force in (roll, sail_angle, wind.angle, wind.speed)
    around (roll0, sail0, wind0).
    """
    # Avoid zero apparent wind breaking friction / sqrt terms inside calculate_sail_force
    wsp0 = max(float(wind0.speed), 1e-9)

    def Fvec_safe(r, sa, w: ApparentWind):
        f = calculate_sail_force(r, w, sa)
        return np.array([f.x, f.y], dtype=float)

    wind0_safe = ApparentWind(
        x=-wsp0 * math.cos(wind0.angle),
        y=-wsp0 * math.sin(wind0.angle),
        angle=wind0.angle,
        speed=wsp0,
    )
    F0 = Fvec_safe(roll0, sail0, wind0_safe)

    def col_plus_minus(getter):
        return (getter(eps) - getter(-eps)) / (2.0 * eps)

    Jr = col_plus_minus(lambda e: Fvec_safe(roll0 + e, sail0, wind0_safe))
    Js = col_plus_minus(lambda e: Fvec_safe(roll0, sail0 + e, wind0_safe))

    def wind_angle_pert(e):
        a = wind0_safe.angle + e
        ax = -wsp0 * math.cos(a)
        ay = -wsp0 * math.sin(a)
        wn = ApparentWind(x=ax, y=ay, angle=a, speed=wsp0)
        return Fvec_safe(roll0, sail0, wn)

    Ja = col_plus_minus(wind_angle_pert)

    def wind_speed_pert(e):
        sp = max(wsp0 + e, 1e-9)
        ax = -sp * math.cos(wind0_safe.angle)
        ay = -sp * math.sin(wind0_safe.angle)
        wn = ApparentWind(x=ax, y=ay, angle=wind0_safe.angle, speed=sp)
        return Fvec_safe(roll0, sail0, wn)

    Jsp = col_plus_minus(wind_speed_pert)

    droll = roll - roll0
    dsail = true_sail_angle - sail0
    da = wind.angle - wind0.angle
    dsp = wind.speed - wind0.speed

    dF = Jr * droll + Js * dsail + Ja * da + Jsp * dsp
    out = F0 + dF
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return SailForce(x=float(out[0]), y=float(out[1]))


def solve_partial_linear(time: float, boat: np.ndarray, x_eq: np.ndarray, u_eq: np.ndarray) -> np.ndarray:
    """
    Hybrid right-hand side: same structure as `simulation.solve`, but
    - rudder/sail forces linearized about (x_eq, u_eq),
    - cos/sin/tan in kinematics and apparent-wind transform linearized about x_eq.

    Parameters
    ----------
    time : float
        ODE time (passed through to wave influence).
    boat : (14,) or (12,) ndarray
        Current state (same layout as `simulation.solve`).
    x_eq : ndarray
        Linearization point state (length >= 12; 14 if actor_dynamics).
    u_eq : (2,) ndarray
        [rudder, sail] reference paired with ``x_eq`` for finite-difference Jacobians.
        For trajectory integration with ``linearization_anchor='previous'``, pass
        ``u_{k-1}`` together with ``x_{k-1}``; actor dynamics still use ``environment``
        (set to current-step commands before calling).
    """
    assert u_eq.shape[0] == 2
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
        rudder_angle = float(boat[RUDDER_STATE])
        sail_angle = float(boat[SAIL_STATE])
        sail_angle_reference = float(environment[SAIL_ANGLE])
        rudder_angle_reference = float(environment[RUDDER_ANGLE])
    else:
        sail_angle = float(environment[SAIL_ANGLE])
        rudder_angle = float(environment[RUDDER_ANGLE])

    wave = environment[WAVE]
    true_wind = environment[TRUE_WIND]
    water_current = environment[WATER_CURRENT]

    vel_x_rel = vel_x - water_current.x
    vel_y_rel = vel_y - water_current.y

    speed = math.sqrt(vel_x_rel**2 + vel_y_rel**2)
    wave_influence = calculate_wave_influence(pos_x, pos_y, yaw, wave, time)

    # Reference (equilibrium) kinematics for linearization
    roll0 = float(x_eq[ROLL])
    pitch0 = float(x_eq[PITCH])
    yaw0 = float(x_eq[YAW])
    vx0 = float(x_eq[VEL_X]) - water_current.x
    vy0 = float(x_eq[VEL_Y]) - water_current.y
    speed0 = math.sqrt(vx0**2 + vy0**2)

    apparent_wind_eq = calculate_apparent_wind(yaw0, vx0, vy0, true_wind, roll0)
    apparent_wind = _apparent_wind_linear(
        yaw, vel_x_rel, vel_y_rel, true_wind, roll, yaw0, vx0, vy0, roll0
    )

    if actor_dynamics:
        rudder0 = float(x_eq[RUDDER_STATE])
        sail_state0 = float(x_eq[SAIL_STATE])
    else:
        rudder0 = float(environment[RUDDER_ANGLE])
        sail_state0 = float(environment[SAIL_ANGLE])

    true_sail_angle = np.sign(apparent_wind.angle) * abs(sail_angle)
    sail0_eff = np.sign(apparent_wind_eq.angle) * abs(sail_state0)

    damping = calculate_damping(vel_x, vel_y, vel_z, roll_rate, pitch_rate, yaw_rate)
    hydrostatic_force, x_hs, y_hs = calculate_hydrostatic_force(pos_z, roll, pitch, wave_influence)
    wave_impedance = calculate_wave_impedance(vel_x_rel, speed)
    lateral_force, lateral_separation = calculate_lateral_force(vel_x_rel, vel_y_rel, roll, speed)

    rudder_fx, rudder_fy = _linearized_rudder_force(speed, rudder_angle, speed0, rudder0)
    rudder_force = RudderForce(x=rudder_fx, y=rudder_fy)

    sail_force = _sail_force_linear(
        roll,
        apparent_wind,
        true_sail_angle,
        roll0,
        sail0_eff,
        apparent_wind_eq,
    )

    # Kinematics: linearize cos/sin in yaw; cos/sin in roll for Euler rates
    delta_pos_x = vel_x * _cos_lin(yaw, yaw0) - vel_y * _sin_lin(yaw, yaw0)
    delta_pos_y = vel_y * _cos_lin(yaw, yaw0) + vel_x * _sin_lin(yaw, yaw0)
    delta_pos_z = vel_z
    delta_roll = roll_rate
    delta_pitch = pitch_rate * _cos_lin(roll, roll0) - yaw_rate * _sin_lin(roll, roll0)
    delta_yaw = yaw_rate * _cos_lin(roll, roll0) + pitch_rate * _sin_lin(roll, roll0)

    delta_vel_x = delta_yaw * vel_y + (
        sail_force.x + lateral_force.x + rudder_force.x + damping.x + wave_impedance + hydrostatic_force.x
    ) / MASS

    delta_vel_y = -delta_yaw * vel_x + (
        (sail_force.y + lateral_force.y + rudder_force.y) * _cos_lin(roll, roll0)
        + hydrostatic_force.y
        + damping.y
    ) / MASS

    delta_vel_z = (
        (sail_force.y + lateral_force.y + rudder_force.y) * _sin_lin(roll, roll0)
        + hydrostatic_force.z
        - GRAVITY_FORCE
        + damping.z
    ) / MASS

    delta_roll_rate = (
        hydrostatic_force.z * y_hs
        - sail_force.y * SAIL_PRESSURE_POINT_HEIGHT
        + damping.roll
    ) / MOI_X

    delta_pitch_rate = (
        sail_force.x * SAIL_PRESSURE_POINT_HEIGHT
        - hydrostatic_force.z * x_hs * _cos_lin(roll, roll0)
        + damping.pitch
        - (MOI_X - MOI_Z) * roll_rate * yaw_rate
    ) / MOI_Y

    delta_yaw_rate = (
        damping.yaw
        - rudder_force.y * DISTANCE_COG_RUDDER
        + sail_force.y * DISTANCE_COG_SAIL_PRESSURE_POINT
        + sail_force.x * _sin_lin(true_sail_angle, sail0_eff) * DISTANCE_MAST_SAIL_PRESSURE_POINT
        + lateral_force.y
        * (
            DISTANCE_COG_KEEL_PRESSURE_POINT * (1.0 - lateral_separation)
            + DISTANCE_COG_KEEL_MIDDLE * lateral_separation
        )
    ) / MOI_Z

    if actor_dynamics:
        delta_rudder = -2.0 * (rudder_angle - rudder_angle_reference)
        max_rudder_speed = math.pi / 30.0
        delta_rudder = float(np.clip(delta_rudder, -max_rudder_speed, max_rudder_speed))
        delta_sail = -0.1 * (sail_angle - sail_angle_reference)
        max_sail_speed = math.pi / 10.0
        delta_sail = float(np.clip(delta_sail, -max_sail_speed, max_sail_speed))

    delta = np.array(
        [
            delta_pos_x,
            delta_pos_y,
            delta_pos_z,
            delta_roll,
            delta_pitch,
            delta_yaw,
            delta_vel_x,
            delta_vel_y,
            delta_vel_z,
            delta_roll_rate,
            delta_pitch_rate,
            delta_yaw_rate,
        ]
    )
    if actor_dynamics:
        delta = np.concatenate((delta, [delta_rudder, delta_sail]))
    return delta
