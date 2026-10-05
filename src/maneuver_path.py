"""Predefined tack/jibe plans and a fillet smoother.

The policy picks one name. This module builds the two-leg polyline in the
world frame and replaces the corner with a circular arc so the heading
controller tracks a feasible path instead of a kink.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

MANEUVER_NAMES = ("short_tack", "long_tack", "short_jibe", "long_jibe")
SHORT_TACK_M = 50.0
LONG_TACK_M = 120.0
SHORT_JIBE_M = 5.0
LONG_JIBE_M = 20.0
JIBE_OFF_RAD = math.radians(30.0)
FILLET_RADIUS_M = 15.0
SAMPLE_DS_M = 2.0


def wrap_pi(angle: float) -> float:
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def decode_maneuver(action: np.ndarray) -> str:
    """Map a scalar in [-1, 1] onto the four plans, equal bins, no deadband."""
    a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
    idx = int(np.clip(math.floor((a + 1.0) * 2.0), 0, 3))
    return MANEUVER_NAMES[idx]


def board_length_m(name: str) -> float:
    n = str(name)
    if "jibe" in n:
        return SHORT_JIBE_M if n.startswith("short") else LONG_JIBE_M
    return SHORT_TACK_M if n.startswith("short") else LONG_TACK_M


def fillet_radius_m(name: str) -> float:
    """Keep the arc smaller than a board so short jibes stay feasible."""
    board = board_length_m(name)
    return float(min(FILLET_RADIUS_M, max(1.5, 0.30 * board)))


def maneuver_headings(name: str, wind_from: float, side: int) -> tuple[float, float]:
    """(first leg, second leg). ``side`` is the first-leg sign, ±1.

    Tack legs sit on the close-hauled limits (wind ± 45°). Jibe legs sit 30°
    either side of dead downwind, so the turn passes the stern through the wind.
    """
    sigma = 1.0 if int(side) >= 0 else -1.0
    if "jibe" in str(name):
        down = float(wind_from) + math.pi
        return wrap_pi(down + sigma * JIBE_OFF_RAD), wrap_pi(down - sigma * JIBE_OFF_RAD)
    nogo = math.radians(45.0)
    return (
        wrap_pi(float(wind_from) + sigma * nogo),
        wrap_pi(float(wind_from) - sigma * nogo),
    )


def starting_side(name: str, yaw: float, wind_from: float) -> int:
    """Stay on the board the bow is already closer to."""
    if "jibe" in str(name):
        center = float(wind_from) + math.pi
    else:
        center = float(wind_from)
    return 1 if wrap_pi(float(yaw) - center) >= 0.0 else -1


def build_maneuver_corners(
    name: str,
    boat_xy: tuple[float, float],
    yaw: float,
    wind_from: float,
) -> np.ndarray:
    """Three corners: boat, end of the first board, end of the second board."""
    side = starting_side(name, yaw, wind_from)
    h1, h2 = maneuver_headings(name, wind_from, side)
    length = board_length_m(name)
    x, y = float(boat_xy[0]), float(boat_xy[1])
    p1 = (x + length * math.cos(h1), y + length * math.sin(h1))
    p2 = (p1[0] + length * math.cos(h2), p1[1] + length * math.sin(h2))
    return np.array([[x, y], [p1[0], p1[1]], [p2[0], p2[1]]], dtype=float)


def _resample_open(a: np.ndarray, b: np.ndarray, ds: float, include_end: bool) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(2)
    b = np.asarray(b, dtype=float).reshape(2)
    dist = float(np.hypot(*(b - a)))
    n = max(1, int(math.ceil(dist / max(ds, 0.5))))
    ts = np.linspace(0.0, 1.0, n + 1)
    if not include_end:
        ts = ts[:-1]
    return a[None, :] + ts[:, None] * (b - a)[None, :]


def _fillet(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float,
    ds: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return (tangent-in point, arc samples including tangent-out) or None."""
    v_back = p0 - p1
    v_fwd = p2 - p1
    l1 = float(np.hypot(*v_back))
    l2 = float(np.hypot(*v_fwd))
    if l1 < 1.0 or l2 < 1.0:
        return None
    u1 = v_back / l1
    u2 = v_fwd / l2
    incoming = -u1
    cosang = float(np.clip(np.dot(incoming, u2), -1.0, 1.0))
    deflect = math.acos(cosang)
    if deflect < math.radians(8.0) or deflect > math.radians(170.0):
        return None
    trim = float(radius) * math.tan(0.5 * deflect)
    trim = min(trim, 0.45 * l1, 0.45 * l2)
    if trim < 0.5:
        return None
    radius_eff = trim / max(math.tan(0.5 * deflect), 1e-6)
    t_in = p1 + u1 * trim
    t_out = p1 + u2 * trim
    # Center sits one radius off the incoming tangent, on the inside of the turn.
    cross = float(incoming[0] * u2[1] - incoming[1] * u2[0])
    if abs(cross) < 1e-8:
        return None
    left = np.array([-incoming[1], incoming[0]], dtype=float)
    center = t_in + (1.0 if cross > 0.0 else -1.0) * left * radius_eff
    a0 = math.atan2(float(t_in[1] - center[1]), float(t_in[0] - center[0]))
    a1 = math.atan2(float(t_out[1] - center[1]), float(t_out[0] - center[0]))
    da = wrap_pi(a1 - a0)
    arc_len = abs(da) * radius_eff
    n = max(2, int(math.ceil(arc_len / max(ds, 0.5))))
    angles = a0 + da * np.linspace(0.0, 1.0, n + 1)
    arc = np.column_stack(
        [center[0] + radius_eff * np.cos(angles), center[1] + radius_eff * np.sin(angles)]
    )
    return t_in, arc


def smooth_polyline(
    pts: np.ndarray,
    radius_m: float = FILLET_RADIUS_M,
    ds_m: float = SAMPLE_DS_M,
) -> np.ndarray:
    """Fillet interior corners, then sample at about ``ds_m``."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return pts.copy()
    if pts.shape[0] == 2:
        return _resample_open(pts[0], pts[1], ds_m, include_end=True)

    chunks: list[np.ndarray] = []
    cursor = pts[0].copy()
    for i in range(1, pts.shape[0] - 1):
        fillet = _fillet(pts[i - 1], pts[i], pts[i + 1], radius_m, ds_m)
        if fillet is None:
            chunks.append(_resample_open(cursor, pts[i], ds_m, include_end=False))
            cursor = pts[i].copy()
            continue
        t_in, arc = fillet
        chunks.append(_resample_open(cursor, t_in, ds_m, include_end=False))
        chunks.append(arc[:-1])
        cursor = arc[-1].copy()
    chunks.append(_resample_open(cursor, pts[-1], ds_m, include_end=True))
    out = np.vstack(chunks)
    keep = np.ones(out.shape[0], dtype=bool)
    if out.shape[0] >= 2:
        step = np.hypot(np.diff(out[:, 0]), np.diff(out[:, 1]))
        keep[1:] = step > 0.05
    return out[keep]


def fraction_along(poly: np.ndarray, xy: tuple[float, float]) -> float:
    """Arc-length fraction of the nearest point on an open polyline."""
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    if p.shape[0] < 2:
        return 1.0
    q = np.asarray(xy, dtype=float).reshape(2)
    seg = np.diff(p, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    total = float(np.sum(seglen))
    if total < 1e-6:
        return 1.0
    best_d = 1e18
    best_s = 0.0
    acc = 0.0
    for i, length in enumerate(seglen):
        length = float(length)
        if length < 1e-9:
            continue
        t = float(np.clip(np.dot(q - p[i], seg[i]) / (length * length), 0.0, 1.0))
        proj = p[i] + t * seg[i]
        dist = float(np.hypot(*(proj - q)))
        if dist < best_d:
            best_d = dist
            best_s = acc + t * length
        acc += length
    return best_s / total
