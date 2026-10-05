"""Classical local planner between fixed global checkpoints.

Emits ``n_points`` knots ``[x, y, yaw, v_surge, yaw_rate]``.

``baseline_like=True`` (default) builds the same local XY polyline as FOLLOW /
``build_offset_waypoints`` (zero lateral offsets) so MPC matches current behavior.
Global checkpoints (10–50 m) remain the mission gates.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from global_checkpoint_plan import nearest_checkpoint_index
from path_guidance import (
    point_at_arc_length_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from sailboat_rl_planner_mpc_env import build_offset_waypoints


def _polyline_arc_samples(xy: np.ndarray, n: int) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    if xy.shape[0] == 1:
        return np.repeat(xy, n, axis=0)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-9:
        return np.repeat(xy[:1], n, axis=0)
    targets = np.linspace(0.0, total, n)
    pts = np.zeros((n, 2), dtype=float)
    j = 0
    for i, s in enumerate(targets):
        while j < len(seg) - 1 and cum[j + 1] < s:
            j += 1
        L = float(seg[j]) if j < len(seg) else 0.0
        a = 0.0 if L < 1e-12 else (s - cum[j]) / L
        pts[i] = (1.0 - a) * xy[j] + a * xy[min(j + 1, len(xy) - 1)]
    return pts


def _catmull_rom(p0, p1, p2, p3, t: float) -> np.ndarray:
    t = float(np.clip(t, 0.0, 1.0))
    t2, t3 = t * t, t * t * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _smooth_path_samples(xy: np.ndarray, densify: int = 4) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    if xy.shape[0] < 2 or densify <= 1:
        return xy
    out = [xy[0]]
    for i in range(len(xy) - 1):
        p1, p2 = xy[i], xy[i + 1]
        p0 = xy[i - 1] if i > 0 else (2.0 * p1 - p2)
        p3 = xy[i + 2] if i + 2 < len(xy) else (2.0 * p2 - p1)
        for t in np.linspace(0.0, 1.0, densify, endpoint=False)[1:]:
            out.append(_catmull_rom(p0, p1, p2, p3, float(t)))
        out.append(p2)
    return np.asarray(out, dtype=float)


def _max_heading_jump(xy: np.ndarray) -> float:
    """Largest |Δheading| between consecutive polyline segments (radians)."""
    pts = np.asarray(xy, dtype=float)
    if pts.shape[0] < 3:
        return 0.0
    max_d = 0.0
    for i in range(pts.shape[0] - 2):
        v0 = pts[i + 1] - pts[i]
        v1 = pts[i + 2] - pts[i + 1]
        if float(np.linalg.norm(v0)) < 1e-6 or float(np.linalg.norm(v1)) < 1e-6:
            continue
        h0 = math.atan2(float(v0[1]), float(v0[0]))
        h1 = math.atan2(float(v1[1]), float(v1[0]))
        max_d = max(max_d, abs(wrap_pi(h1 - h0)))
    return float(max_d)


def _limit_polyline_yaw_rate(
    xy: np.ndarray,
    *,
    speed: float,
    max_yaw_rate: float = 0.35,
) -> np.ndarray:
    """
    Soft geometric filter: pull each knot so heading change / (ds/v) <= max_yaw_rate.

    Keeps the first point fixed; subsequent points are moved onto a cone around
    the previous segment heading when the implied yaw rate is too large.
    """
    pts = np.asarray(xy, dtype=float).copy()
    if pts.shape[0] < 3 or max_yaw_rate <= 0.0:
        return pts
    v = max(0.5, float(speed))
    for i in range(1, pts.shape[0] - 1):
        v_prev = pts[i] - pts[i - 1]
        ds_prev = float(np.linalg.norm(v_prev))
        if ds_prev < 1e-6:
            continue
        hdg = math.atan2(float(v_prev[1]), float(v_prev[0]))
        v_next = pts[i + 1] - pts[i]
        ds_next = float(np.linalg.norm(v_next))
        if ds_next < 1e-6:
            continue
        hdg_next = math.atan2(float(v_next[1]), float(v_next[0]))
        dyaw = wrap_pi(hdg_next - hdg)
        dt = max(ds_next / v, 1e-3)
        if abs(dyaw) / dt <= max_yaw_rate:
            continue
        # Clamp turn to max_yaw_rate * dt, keep segment length.
        dyaw_lim = math.copysign(max_yaw_rate * dt, dyaw)
        hdg_lim = hdg + dyaw_lim
        pts[i + 1, 0] = pts[i, 0] + ds_next * math.cos(hdg_lim)
        pts[i + 1, 1] = pts[i, 1] + ds_next * math.sin(hdg_lim)
    return pts


def _fill_state_from_xy(pts: np.ndarray, *, geom, s_progress: float, speed: float) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    m = pts.shape[0]
    v = max(0.5, float(speed))
    out = np.zeros((m, 5), dtype=float)
    yaw_prev = None
    yaw0 = float(tangent_heading_at_arc_length_geom(geom, float(s_progress)))
    for k in range(m):
        if k < m - 1:
            dx = pts[k + 1, 0] - pts[k, 0]
            dy = pts[k + 1, 1] - pts[k, 1]
        else:
            dx = pts[k, 0] - pts[max(k - 1, 0), 0]
            dy = pts[k, 1] - pts[max(k - 1, 0), 1]
        if abs(dx) + abs(dy) > 1e-9:
            yaw = math.atan2(dy, dx)
        else:
            yaw = yaw_prev if yaw_prev is not None else yaw0
        if yaw_prev is not None:
            yaw = yaw_prev + wrap_pi(yaw - yaw_prev)
        elif k == 0:
            yaw = yaw0
        if k < m - 1 and abs(dx) + abs(dy) > 1e-9:
            ds_k = math.hypot(dx, dy)
            dyaw = wrap_pi(math.atan2(dy, dx) - yaw)
            r = dyaw / max(ds_k / v, 1e-3)
        else:
            r = out[k - 1, 4] if k > 0 else 0.0
        out[k] = (pts[k, 0], pts[k, 1], yaw, v, r)
        yaw_prev = yaw
    return out


def plan_local_state_traj(
    geom,
    checkpoints: np.ndarray,
    *,
    s_progress: float,
    speed: float,
    n_points: int = 10,
    lookahead_m: float = 100.0,
    path_sample_ds: float = 2.0,
    waypoint_spacing_m: float = 20.0,
    min_speed: float = 0.5,
    boat_xy: Optional[tuple[float, float]] = None,
    blend_boat: bool = False,
    smooth: bool = False,
    baseline_like: bool = True,
) -> np.ndarray:
    """
    Build ``(n_points, 5)`` local state trajectory.

    baseline_like: identical XY to FOLLOW zero-plan, then fill yaw/v/r.
    Otherwise: dense path samples covering upcoming global gates.
    """
    cps = np.asarray(checkpoints, dtype=float)
    n_points = max(2, int(n_points))
    v = max(float(min_speed), float(speed))
    s0 = float(s_progress)

    if baseline_like:
        n_wp = max(1, n_points - 1)
        zeros = np.zeros(n_wp, dtype=float)
        pts = build_offset_waypoints(
            geom, s0, zeros, ds=float(waypoint_spacing_m), max_lat_m=1.0
        )
        if pts.shape[0] != n_points:
            pts = _polyline_arc_samples(pts, n_points)
        return _fill_state_from_xy(pts, geom=geom, s_progress=s0, speed=v)

    perim = max(float(geom.perim), 1e-6)
    s0c = float(np.clip(s0, 0.0, perim))
    i_next = nearest_checkpoint_index(cps, s0c, ahead=True)
    s_gate = float(cps[min(i_next, len(cps) - 1), 2])
    s1 = min(perim, max(s0c + float(lookahead_m), s_gate + 1e-3))
    if s1 <= s0c + 1e-6:
        s1 = min(perim, s0c + max(float(lookahead_m), 10.0))

    ds = max(0.5, float(path_sample_ds))
    ss = np.arange(s0c, s1 + 0.5 * ds, ds, dtype=float)
    if ss.size == 0 or ss[-1] < s1 - 1e-6:
        ss = np.append(ss, s1)
    for i in range(i_next, min(i_next + 8, len(cps))):
        s_cp = float(cps[i, 2])
        if s0c - 1e-6 <= s_cp <= s1 + 1e-6:
            ss = np.append(ss, s_cp)
    ss = np.unique(np.clip(ss, s0c, s1))

    xy = np.zeros((len(ss), 2), dtype=float)
    for i, s in enumerate(ss):
        x, y, _ = point_at_arc_length_geom(geom, float(s))
        xy[i] = (x, y)

    if blend_boat and boat_xy is not None:
        bx, by = float(boat_xy[0]), float(boat_xy[1])
        if math.hypot(bx - xy[0, 0], by - xy[0, 1]) > 1.0:
            xy = np.vstack([[bx, by], xy])

    if smooth and xy.shape[0] >= 3:
        xy = _smooth_path_samples(xy, densify=3)

    pts = _polyline_arc_samples(xy, n_points)
    return _fill_state_from_xy(pts, geom=geom, s_progress=s0c, speed=v)


def plan_local_through_selected(
    geom,
    selected_xy: np.ndarray,
    *,
    s_progress: float,
    speed: float,
    n_points: int = 10,
    boat_xy: Optional[tuple[float, float]] = None,
    path_sample_ds: float = 2.0,
) -> np.ndarray:
    """
    Local state traj through RL-selected checkpoint XY (in order).

    Densifies along the reference path between consecutive selected points
    (by projecting to arc length), then resamples to ``n_points`` and fills
    ``(x, y, yaw, v_surge, yaw_rate)``.
    """
    sel = np.asarray(selected_xy, dtype=float).reshape(-1, 2)
    if sel.shape[0] < 1:
        raise ValueError("need at least 1 selected checkpoint")
    n_points = max(2, int(n_points))
    v = max(0.5, float(speed))
    perim = max(float(geom.perim), 1e-6)

    # Map selected XY to arc lengths (nearest path projection via dense search).
    def _xy_to_s(x: float, y: float) -> float:
        best_s, best_d = 0.0, 1e18
        for s in np.linspace(0.0, perim, max(50, int(perim / 2.0)), endpoint=False):
            px, py, _ = point_at_arc_length_geom(geom, float(s))
            d = (px - x) ** 2 + (py - y) ** 2
            if d < best_d:
                best_d, best_s = d, float(s)
        return best_s

    s_list = [_xy_to_s(float(p[0]), float(p[1])) for p in sel]
    # Keep non-decreasing along the open path.
    for i in range(1, len(s_list)):
        if s_list[i] < s_list[i - 1]:
            s_list[i] = s_list[i - 1]

    s0 = float(np.clip(s_progress, 0.0, perim))
    s_nodes = [s0] + s_list
    ds = max(0.5, float(path_sample_ds))
    ss = []
    for a, b in zip(s_nodes[:-1], s_nodes[1:]):
        if b <= a + 1e-6:
            ss.append(a)
            continue
        ss.extend(list(np.arange(a, b, ds)))
        ss.append(b)
    ss = np.unique(np.clip(np.asarray(ss, dtype=float), 0.0, perim))
    if ss.size == 0:
        ss = np.array([s0], dtype=float)

    xy = np.zeros((len(ss), 2), dtype=float)
    for i, s in enumerate(ss):
        x, y, _ = point_at_arc_length_geom(geom, float(s))
        xy[i] = (x, y)

    if boat_xy is not None:
        bx, by = float(boat_xy[0]), float(boat_xy[1])
        if math.hypot(bx - xy[0, 0], by - xy[0, 1]) > 1.0:
            xy = np.vstack([[bx, by], xy])

    pts = _polyline_arc_samples(xy, n_points)
    return _fill_state_from_xy(pts, geom=geom, s_progress=s0, speed=v)


def _moving_average_xy(xy: np.ndarray, window: int = 5) -> np.ndarray:
    """Light endpoint-preserving smooth for MPC reference."""
    xy = np.asarray(xy, dtype=float)
    n = xy.shape[0]
    w = int(window)
    if n < 3 or w <= 1:
        return xy
    w = min(w, n if n % 2 == 1 else n - 1)
    if w < 3:
        return xy
    half = w // 2
    out = xy.copy()
    for i in range(1, n - 1):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.mean(xy[lo:hi], axis=0)
    out[0] = xy[0]
    out[-1] = xy[-1]
    return out


def plan_local_from_free_waypoints(
    waypoints_xy: np.ndarray,
    *,
    geom,
    s_progress: float,
    speed: float,
    n_out: int = 10,
    boat_xy: Optional[tuple[float, float]] = None,
    densify: int = 6,
    sample_ds_m: float = 2.0,
    smooth_window: int = 1,
    max_yaw_rate: float = 0.35,
) -> np.ndarray:
    """
    Free local plan: Catmull-Rom through RL waypoints (may leave the global path).

    Keep ``n_out`` modest (~10). The table waypoint MPC indexes
    ``traj[(next_wp + k) % T]`` over the horizon; a 50-knot polyline made
    FOLLOW drift off-path in eval.

    ``max_yaw_rate`` (rad/s) limits implied path curvature after densify so MPC
    is not fed sharp zig-zags.

    ``waypoints_xy`` shape ``(M, 2)``. Returns ``(n_out, 5)`` =
    ``[x, y, yaw, v_surge, yaw_rate]``.
    """
    wps = np.asarray(waypoints_xy, dtype=float).reshape(-1, 2)
    if wps.shape[0] < 1:
        raise ValueError("need at least 1 waypoint")
    n_out = max(2, int(n_out))
    v = max(0.5, float(speed))
    s0 = float(s_progress)

    xy = wps
    if boat_xy is not None:
        bx, by = float(boat_xy[0]), float(boat_xy[1])
        if math.hypot(bx - xy[0, 0], by - xy[0, 1]) > 0.5:
            xy = np.vstack([[bx, by], xy])

    densify = max(2, int(densify))
    sharp = _max_heading_jump(xy) > math.radians(40.0)
    if xy.shape[0] >= 2 and not sharp:
        xy = _smooth_path_samples(xy, densify=densify)

    pts = _polyline_arc_samples(xy, n_out)
    # Catmull-Rom + yaw-rate cap bow a 90° corner to the outside (wrong way).
    if float(max_yaw_rate) > 0.0 and not sharp:
        pts = _limit_polyline_yaw_rate(pts, speed=v, max_yaw_rate=float(max_yaw_rate))
    return _fill_state_from_xy(pts, geom=geom, s_progress=s0, speed=v)
