"""Shared deterministic sail commands for all controllers."""

from __future__ import annotations

import math

import numpy as np

from sail_angle import sail_angle
from simulation import (
    POS_X,
    POS_Y,
    ROLL,
    SAIL_STRETCHING,
    TRUE_WIND,
    VEL_X,
    VEL_Y,
    YAW,
    calculate_apparent_wind,
    environment,
)

SAIL_MODES = ("free", "apparent_wind", "aw_lut", "schedule")

# Two-point AWA LUT. This plant + xy LinearMPC only tracks ~41–48° (the
# time schedule). A sailing polar (sheet in upwind, ease to 90° downwind)
# weather-helms on tacks and hunts the sheet through bends (v15 analytic;
# first LUT 30–52° FOLLOW: −135 38% sawtooth, +45 72% jitter at the turn).
AW_SAIL_CLOSE_DEG = 41.0
AW_SAIL_REACH_DEG = 48.0
# Hysteresis: hold last command between these |AWA| bounds so tacks do not
# pump 41↔48 every time AWA crosses a knot.
AW_SAIL_CLOSE_AWA_DEG = 50.0
AW_SAIL_REACH_AWA_DEG = 90.0

# Documented interp shape (same two values). Runtime uses hysteresis below.
AW_SAIL_LUT_DEG = np.array(
    [
        (0.0, AW_SAIL_CLOSE_DEG),
        (AW_SAIL_CLOSE_AWA_DEG, AW_SAIL_CLOSE_DEG),
        (AW_SAIL_REACH_AWA_DEG, AW_SAIL_REACH_DEG),
        (180.0, AW_SAIL_REACH_DEG),
    ],
    dtype=float,
)


def _awa_deg_from_state(state: np.ndarray) -> float:
    yaw = float(state[YAW])
    vx = float(state[VEL_X])
    vy = float(state[VEL_Y])
    roll = float(state[ROLL])
    tw = environment[TRUE_WIND]
    aw = calculate_apparent_wind(yaw, vx, vy, tw, roll)
    return float(abs(math.degrees(float(aw.angle))))


def sail_from_apparent_wind(
    state: np.ndarray,
    *,
    min_sail: float,
    max_sail: float,
) -> float:
    """Same mapping as ``run.simulate`` direct sail (``sail_angle`` + apparent wind)."""
    yaw = float(state[YAW])
    vx = float(state[VEL_X])
    vy = float(state[VEL_Y])
    roll = float(state[ROLL])
    tw = environment[TRUE_WIND]
    aw = calculate_apparent_wind(yaw, vx, vy, tw, roll)
    cmd = float(sail_angle(float(aw.angle), float(aw.speed), float(SAIL_STRETCHING)))
    return float(np.clip(cmd, min_sail, max_sail))


def sail_lut_deg_at_awa(awa_deg: float) -> float:
    """Piecewise-linear sheet [deg] vs |AWA| [deg]."""
    x = float(np.clip(abs(awa_deg), 0.0, 180.0))
    knots = AW_SAIL_LUT_DEG
    return float(np.interp(x, knots[:, 0], knots[:, 1]))


def sail_from_aw_lut(
    state: np.ndarray,
    *,
    min_sail: float,
    max_sail: float,
    last_sail: float | None = None,
) -> float:
    """AWA sheet with hysteresis: 41° close / 48° reach, never tighter than cruise."""
    awa = _awa_deg_from_state(state)
    if awa <= AW_SAIL_CLOSE_AWA_DEG:
        deg = AW_SAIL_CLOSE_DEG
    elif awa >= AW_SAIL_REACH_AWA_DEG:
        deg = AW_SAIL_REACH_DEG
    elif last_sail is not None:
        prev = math.degrees(float(last_sail))
        mid = 0.5 * (AW_SAIL_CLOSE_DEG + AW_SAIL_REACH_DEG)
        deg = AW_SAIL_CLOSE_DEG if prev <= mid else AW_SAIL_REACH_DEG
    else:
        deg = sail_lut_deg_at_awa(awa)
    return float(np.clip(math.radians(deg), min_sail, max_sail))


def make_predefined_sail_schedule(
    episode_seconds: float,
    sample_time: float,
) -> np.ndarray:
    """Time schedule from ``run.scenario_1`` / routing-table MPC rollouts."""
    from simulation import pi

    n = int(episode_seconds / sample_time) + 1
    arr = np.ones(n, dtype=float)
    st = float(sample_time)
    arr[: int(30 / st)] = 48 * pi / 180
    arr[int(30 / st) : int(50 / st)] = 48 * pi / 180
    arr[int(58 / st) :] = 41 * pi / 180
    return arr


def schedule_sail_at(schedule: np.ndarray, step_idx: int) -> float:
    i = min(max(0, int(step_idx)), int(schedule.shape[0]) - 1)
    return float(schedule[i])


def commands_to_policy_action(
    rudder: float,
    sail: float | None,
    *,
    max_rudder: float,
    max_sail: float,
    min_sail: float,
    sail_mode: str,
) -> np.ndarray:
    """Map physical commands to normalized policy action (1-D if sail is fixed)."""
    a0 = float(np.clip(rudder / max(max_rudder, 1e-6), -1.0, 1.0))
    if sail_mode == "free":
        assert sail is not None
        a1 = float(
            np.clip(2.0 * (sail - min_sail) / max(max_sail - min_sail, 1e-6) - 1.0, -1.0, 1.0)
        )
        return np.array([a0, a1], dtype=np.float32)
    return np.array([a0], dtype=np.float32)


def apply_commands_to_sim(
    env,
    state: np.ndarray,
    rudder: float,
    sail: float,
) -> tuple[float, float]:
    """Write actuator commands, honoring fixed ``sail_mode`` on the env."""
    import simulation as sim_module

    sail_cmd = float(sail)
    if getattr(env, "sail_mode", "free") != "free":
        sail_cmd = float(env._resolve_sail_command(state, sail_cmd))
    sim_module.environment[sim_module.RUDDER_ANGLE] = float(rudder)
    sim_module.environment[sim_module.SAIL_ANGLE] = sail_cmd
    return float(rudder), sail_cmd
