#!/usr/bin/env python3
"""Load simulation log CSV (full or legacy 6-column Inputs.csv)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from simulation import (
    POS_X,
    POS_Y,
    YAW,
    VEL_X,
    VEL_Y,
    VEL_Z,
    ROLL,
    PITCH,
    YAW_RATE,
    actor_dynamics,
)


def _col(row: dict, *names: str, default=np.nan):
    for n in names:
        if n in row and row[n] not in ("", None):
            try:
                return float(row[n])
            except (TypeError, ValueError):
                pass
    return default


def load_sim_csv(csv_path: str | Path) -> dict:
    """
    Return dict with keys: t, x (n_states×N), r, sail, ref_heading, ref_points, wind_log, aw_log.
    Legacy 6-column files get velocities estimated by differentiation.
    """
    path = Path(csv_path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("empty csv: %s" % path)

    fields = {k.strip(): k for k in rows[0].keys()}
    legacy = "Rudder" not in fields and "Rudder Angle" in fields

    n = len(rows)
    n_states = 14 if actor_dynamics else 12
    x = np.zeros((n_states, n))
    t = np.zeros(n)
    r = np.zeros(n)
    sail = np.zeros(n)
    ref_heading = np.zeros(n)
    ref_points = np.zeros((n, 2))
    wind_log = np.zeros((n, 2))
    aw_log = np.zeros((n, 2))

    for i, row in enumerate(rows):
        # normalize keys (strip spaces)
        row = {k.strip(): v for k, v in row.items()}
        t[i] = _col(row, "Time")
        x[POS_X, i] = _col(row, "X", "X Position")
        x[POS_Y, i] = _col(row, "Y", "Y Position")
        x[YAW, i] = _col(row, "Yaw", "Heading")
        x[VEL_X, i] = _col(row, "Vx")
        x[VEL_Y, i] = _col(row, "Vy")
        x[VEL_Z, i] = _col(row, "Vz", default=0.0)
        x[ROLL, i] = _col(row, "Roll", default=0.0)
        x[PITCH, i] = _col(row, "Pitch", default=0.0)
        x[YAW_RATE, i] = _col(row, "YawRate", default=0.0)
        r[i] = _col(row, "Rudder", "Rudder Angle")
        sail[i] = _col(row, "Sail", "Sail Angle")
        ref_heading[i] = _col(row, "RefHeading", default=0.0)
        ref_points[i, 0] = _col(row, "RefLx", default=0.0)
        ref_points[i, 1] = _col(row, "RefLy", default=0.0)
        wind_log[i, 0] = _col(row, "WindSpeed", default=np.nan)
        aw_log[i, 0] = _col(row, "ApparentWindSpeed", default=np.nan)

    # Legacy: estimate velocities & yaw rate from position/yaw
    if legacy or not np.any(np.isfinite(x[VEL_X, :])):
        dt = np.diff(t)
        dt[dt < 1e-9] = np.nan
        x[VEL_X, 1:] = np.diff(x[POS_X, :]) / dt
        x[VEL_Y, 1:] = np.diff(x[POS_Y, :]) / dt
        x[VEL_X, 0] = x[VEL_X, 1]
        x[VEL_Y, 0] = x[VEL_Y, 1]
        dyaw = np.diff(np.unwrap(x[YAW, :]))
        x[YAW_RATE, 1:] = dyaw / dt
        x[YAW_RATE, 0] = x[YAW_RATE, 1]

    # Fill missing wind with nan -> caller can substitute constant
    if not np.any(np.isfinite(wind_log[:, 0])):
        wind_log[:, 0] = np.nan
    if not np.any(np.isfinite(aw_log[:, 0])):
        aw_log[:, 0] = np.nan

    return dict(
        t=t, x=x, r=r, sail=sail, ref_heading=ref_heading,
        ref_points=ref_points, wind_log=wind_log, aw_log=aw_log, legacy=legacy,
    )
