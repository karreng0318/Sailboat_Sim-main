"""
Physics/environment setup matching ``run.py`` ``scenario_1``.

Used by RL training and MPC behavioral cloning so the plant matches the paper
simulator: JONSWAP waves (fixed ``wave_direction``), water current, OU gusts,
and the same trajectory resolution (10k generated / 5k control points).
"""

from __future__ import annotations

import math
import os
from collections import namedtuple
from math import atan2, pi, sqrt

import numpy as np

from simulation import TRUE_WIND, WAVE, WATER_CURRENT, param_dict

try:
    from gusts import GustGenerator
except ImportError:
    GustGenerator = None  # type: ignore

try:
    from waves import JONSWAP
except ImportError:
    JONSWAP = None  # type: ignore

MAX_CONTROL_TRAJ_POINTS = 5000
DEFAULT_TRAJ_POINTS = int(os.environ.get("SAILBOAT_TRAJ_POINTS", "10000"))
DEFAULT_EPISODE_SECONDS = 720.0
DEFAULT_SAMPLE_TIME = 0.1


def build_jonswap_wave():
    """JONSWAP sea state from YAML (``wave_direction`` independent of wind)."""
    init = param_dict["simulator"]["initial"]
    waves_cfg = init.get("waves", {})
    if JONSWAP is None:
        Wave = namedtuple("Wave", "length, direction, amplitude")
        return Wave(
            float(init.get("wave_length", 2.0)),
            float(init.get("wave_direction", 0.0)),
            float(init.get("wave_amplitude", 0.0)),
        )
    wave_dir_rad = float(init.get("wave_direction", 0.0)) * pi / 180.0
    return JONSWAP(
        wind_speed=float(waves_cfg.get("wind_speed", 5.0)),
        wind_dir=wave_dir_rad,
        gamma=float(waves_cfg.get("gamma", 3.3)),
        num_components=int(waves_cfg.get("num_components", 256)),
        seed=waves_cfg.get("seed", None),
    )


def build_true_wind(strength: float, direction_rad: float):
    TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
    return TrueWind(
        strength * math.cos(direction_rad),
        strength * math.sin(direction_rad),
        float(strength),
        float(direction_rad),
    )


def build_water_current():
    WaterCurrent = namedtuple("WaterCurrent", "x, y, speed, direction")
    init = param_dict["simulator"]["initial"]
    speed = float(init.get("water_current_speed", 0.0))
    direction_rad = float(init.get("water_current_direction", 0.0)) * pi / 180.0
    return WaterCurrent(
        speed * math.cos(direction_rad),
        speed * math.sin(direction_rad),
        speed,
        direction_rad,
    )


def build_run_py_environment(
    *,
    wind_strength: float | None = None,
    wind_direction_rad: float | None = None,
) -> list:
    """Environment vector matching ``run.py`` after JONSWAP + current setup."""
    init = param_dict["simulator"]["initial"]
    ws = float(wind_strength if wind_strength is not None else init.get("wind_strength", 5.0))
    wd = float(
        wind_direction_rad
        if wind_direction_rad is not None
        else float(init.get("wind_direction", 90.0)) * pi / 180.0
    )
    return [
        0.0,  # SAIL_ANGLE placeholder
        0.0,  # RUDDER_ANGLE
        build_true_wind(ws, wd),
        build_jonswap_wave(),
        [],  # OBSTACLES
        build_water_current(),
    ]


def create_gust_generator(seed=None):
    gusts_cfg = param_dict["simulator"]["initial"].get("gusts", {})
    if GustGenerator is None or not gusts_cfg.get("enabled", False):
        return None, 0.0
    gseed = seed if seed is not None else gusts_cfg.get("seed", None)
    gen = GustGenerator(
        tau=float(gusts_cfg.get("tau", 5.0)),
        sigma=float(gusts_cfg.get("sigma", 1.0)),
        seed=gseed,
    )
    reset_interval = float(gusts_cfg.get("reset_interval", 20.0))
    return gen, reset_interval


def apply_run_py_gusts(
    gust_gen,
    base_wind,
    *,
    sample_time: float,
    sim_time: float,
    last_reset_time: float,
    reset_interval: float,
) -> tuple[object, float]:
    """
    Replicate ``run.simulate`` gust logic: on each ``reset_interval``, sample one
    OU step, add to nominal wind, then reset the gust state.
    """
    TrueWind = namedtuple("TrueWind", "x, y, strength, direction")
    gx, gy = 0.0, 0.0
    new_last = last_reset_time
    tw = base_wind

    if gust_gen is not None:
        if (
            reset_interval > 0.0
            and (sim_time - last_reset_time) >= reset_interval
        ):
            gx, gy = gust_gen.step(sample_time)
            new_last = sim_time
            gust_gen.reset()

        wx = float(base_wind.x) + gx
        wy = float(base_wind.y) + gy
        tw = TrueWind(wx, wy, sqrt(wx * wx + wy * wy), atan2(wy, wx))

    return tw, new_last
