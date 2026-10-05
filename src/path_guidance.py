"""Polyline projection and lookahead (shared by RL env and run.py guidance)."""

from __future__ import annotations

import builtins
import math
from dataclasses import dataclass

import numpy as np

MAX_CONTROL_TRAJ_POINTS = 5000


def wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def polyline_edge_lengths(traj_xy: np.ndarray, closed: bool) -> np.ndarray:
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n < 2:
        return np.array([], dtype=float)
    if closed:
        j = (np.arange(n) + 1) % n
        d = traj_xy[j] - traj_xy
    else:
        d = np.diff(traj_xy, axis=0)
    return np.linalg.norm(d, axis=1)


@dataclass
class PolylineGeom:
    traj: np.ndarray
    closed: bool
    lens: np.ndarray
    cum_starts: np.ndarray
    cum_ends: np.ndarray
    perim: float
    n: int
    sj_idx: np.ndarray


def prepare_polyline_geometry(traj_xy: np.ndarray, closed: bool) -> PolylineGeom:
    traj = np.asarray(traj_xy, dtype=float)
    closed = bool(closed)
    n = int(traj.shape[0])
    lens = polyline_edge_lengths(traj, closed)
    cum_starts = np.concatenate([[0.0], np.cumsum(lens[:-1])]) if lens.size else np.array([0.0])
    cum_ends = cum_starts + lens if lens.size else np.array([0.0])
    perim = float(np.sum(lens))
    if closed:
        sj_idx = (np.arange(len(lens)) + 1) % n
    else:
        sj_idx = np.arange(1, len(lens) + 1)
    return PolylineGeom(traj, closed, lens, cum_starts, cum_ends, perim, n, sj_idx)


def estimate_loop_duration_seconds(
    traj_xy: np.ndarray,
    speed_mps: float = 1.2,
    margin: float = 1.2,
) -> float:
    """Rough time [s] to sail one full loop at ``speed_mps``."""
    traj_xy = np.asarray(traj_xy, dtype=float)
    closed = infer_polyline_closed(traj_xy)
    geom = prepare_polyline_geometry(traj_xy, closed)
    spd = max(float(speed_mps), 0.3)
    return float(geom.perim / spd * margin)


def truncate_trajectory_to_arc_length(
    traj_xy: np.ndarray, max_arc_m: float, closed: bool | None = None
) -> tuple[np.ndarray, bool]:
    """
    Return the path from arc length 0 up to ``max_arc_m`` as an **open** polyline.
    Used for curriculum training on the first leg of a long loop.
    """
    traj_xy = np.asarray(traj_xy, dtype=float)
    if closed is None:
        closed = infer_polyline_closed(traj_xy)
    geom = prepare_polyline_geometry(traj_xy, closed)
    if geom.perim < 1e-6 or float(max_arc_m) >= geom.perim * 0.98:
        return traj_xy, bool(closed)
    max_arc_m = float(max(1.0, max_arc_m))
    n_pts = max(30, int(80 * max_arc_m / max(geom.perim, 1.0)))
    ss = np.linspace(0.0, min(max_arc_m, geom.perim * 0.98), n_pts)
    pts = np.zeros((len(ss), 2), dtype=float)
    for i, s in enumerate(ss):
        x, y, _ = point_at_arc_length_geom(geom, float(s))
        pts[i, 0] = x
        pts[i, 1] = y
    return pts, False


def downsample_trajectory(traj_xy: np.ndarray, max_points: int) -> np.ndarray:
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n <= max_points:
        return traj_xy
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return traj_xy[idx]


def infer_polyline_closed(traj_xy: np.ndarray) -> bool:
    traj_xy = np.asarray(traj_xy, dtype=float)
    n = traj_xy.shape[0]
    if n < 4:
        return False
    d_end = math.hypot(float(traj_xy[0, 0] - traj_xy[-1, 0]), float(traj_xy[0, 1] - traj_xy[-1, 1]))
    lens_o = polyline_edge_lengths(traj_xy, closed=False)
    p_open = float(np.sum(lens_o)) if lens_o.size else 0.0
    if p_open < 1e-6:
        return False
    return d_end < builtins.max(40.0, 0.08 * p_open)


def project_point_on_polyline_geom(geom: PolylineGeom, px: float, py: float):
    if geom.lens.size == 0:
        return 0.0, 0, 0.0
    ax = geom.traj[: len(geom.lens), 0]
    ay = geom.traj[: len(geom.lens), 1]
    bx = geom.traj[geom.sj_idx, 0]
    by = geom.traj[geom.sj_idx, 1]
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    denom = abx * abx + aby * aby
    u = np.zeros_like(denom)
    mask = denom > 1e-18
    u[mask] = (apx[mask] * abx[mask] + apy[mask] * aby[mask]) / denom[mask]
    u = np.clip(u, 0.0, 1.0)
    qx = ax + u * abx
    qy = ay + u * aby
    d2 = (px - qx) ** 2 + (py - qy) ** 2
    si = int(np.argmin(d2))
    best_s = float(geom.cum_starts[si] + u[si] * geom.lens[si])
    return best_s, si, float(u[si])


def point_at_arc_length_geom(geom: PolylineGeom, s: float):
    if geom.perim < 1e-9:
        return float(geom.traj[0, 0]), float(geom.traj[0, 1]), 0
    if geom.closed:
        s = float(s) % geom.perim
    else:
        s = float(builtins.min(builtins.max(0.0, s), geom.perim))
    si = int(np.searchsorted(geom.cum_ends, s, side="right") - 1)
    si = builtins.max(0, builtins.min(si, len(geom.lens) - 1))
    seg_start = float(geom.cum_starts[si])
    u = (s - seg_start) / float(geom.lens[si]) if geom.lens[si] > 1e-12 else 0.0
    u = builtins.max(0.0, builtins.min(1.0, u))
    ax, ay = float(geom.traj[si, 0]), float(geom.traj[si, 1])
    sj = int(geom.sj_idx[si])
    bx, by = float(geom.traj[sj, 0]), float(geom.traj[sj, 1])
    return ax + u * (bx - ax), ay + u * (by - ay), sj % geom.n


def tangent_heading_at_arc_length_geom(geom: PolylineGeom, s: float, ds: float = 2.0) -> float:
    x0, y0, _ = point_at_arc_length_geom(geom, s)
    x1, y1, _ = point_at_arc_length_geom(geom, s + float(ds))
    return math.atan2(float(y1) - float(y0), float(x1) - float(x0))


def align_arc_to_forward_progress(s_raw: float, s_prev: float, perim: float) -> float:
    if perim < 1e-9:
        return float(s_raw)
    best_cand = float(s_raw)
    best_fwd = float("inf")
    for k in (-1, 0, 1):
        cand = float(s_raw) + float(k) * perim
        fwd = (cand - float(s_prev)) % perim
        if fwd < best_fwd:
            best_fwd = fwd
            best_cand = cand
    return best_cand


def crossed_lap_start_vertex(
    s_prev: float,
    s_new: float,
    perim: float,
    px: float,
    py: float,
    start_xy: tuple[float, float],
    *,
    capture_m: float = 25.0,
    min_prior_frac: float = 0.45,
) -> bool:
    """
    Detect lap completion at the path start.

    Triggers when arc-length progress crosses the loop seam (end -> start) or when
    the boat re-enters a capture disc around ``start_xy`` after substantial progress.
    """
    if perim < 1e-9:
        return False
    s_prev_m = float(s_prev) % perim
    s_new_m = float(s_new) % perim
    seam = s_prev_m > 0.70 * perim and s_new_m < 0.30 * perim
    sx, sy = float(start_xy[0]), float(start_xy[1])
    near_start = math.hypot(px - sx, py - sy) < float(capture_m)
    progressed = float(s_prev) >= min_prior_frac * perim or s_prev_m > 0.70 * perim
    return bool(seam or (near_start and progressed))


def arc_length_at_xy_forward(
    geom: PolylineGeom,
    x: float,
    y: float,
    s_prev: float | None,
) -> float:
    """Forward-aligned arc length on ``geom`` for the point nearest ``(x, y)``."""
    s_raw, _, _ = project_point_on_polyline_geom(geom, float(x), float(y))
    if geom.closed and s_prev is not None and geom.perim > 1e-9:
        return align_arc_to_forward_progress(s_raw, float(s_prev), geom.perim)
    return float(s_raw)


@dataclass
class CheckpointTracker:
    """
    Sequential checkpoints on a closed path.

    The boat targets checkpoint ``idx``; on capture, ``idx`` advances to the next vertex.
    """

    checkpoints: np.ndarray
    capture_m: float = 25.0
    idx: int = 0
    captures_total: int = 0

    @classmethod
    def from_vertices(
        cls,
        vertices: np.ndarray,
        *,
        capture_m: float = 25.0,
    ) -> CheckpointTracker:
        return cls(
            checkpoints=np.asarray(vertices, dtype=float).copy(),
            capture_m=float(capture_m),
        )

    def init_from_boat(self, px: float, py: float) -> None:
        """Target the checkpoint after the nearest vertex (boat starts on a vertex)."""
        n = int(self.checkpoints.shape[0])
        if n == 0:
            return
        dists = np.linalg.norm(self.checkpoints - np.array([px, py]), axis=1)
        nearest = int(np.argmin(dists))
        self.idx = (nearest + 1) % n
        self.captures_total = 0

    def current_xy(self) -> tuple[float, float]:
        tx, ty = self.checkpoints[int(self.idx)]
        return float(tx), float(ty)

    def target_arc_length(
        self,
        geom: PolylineGeom,
        s_prev: float | None,
        *,
        idx: int | None = None,
    ) -> float:
        use_idx = int(self.idx if idx is None else idx)
        tx, ty = self.checkpoints[use_idx]
        return arc_length_at_xy_forward(geom, tx, ty, s_prev)

    def update(self, px: float, py: float) -> dict[str, float | int | bool]:
        tx, ty = self.current_xy()
        dist = math.hypot(tx - float(px), ty - float(py))
        captured = dist < float(self.capture_m)
        lap_completed = False
        captured_idx = int(self.idx)
        if captured:
            n = int(self.checkpoints.shape[0])
            self.captures_total += 1
            self.idx = (int(self.idx) + 1) % n
            lap_completed = int(self.idx) == 0
        return {
            "captured": captured,
            "dist_to_checkpoint": float(dist),
            "checkpoint_idx": captured_idx if captured else int(self.idx),
            "next_checkpoint_idx": int(self.idx),
            "captures_total": int(self.captures_total),
            "lap_completed": bool(lap_completed),
        }


def lookahead_polyline_target(
    geom: PolylineGeom,
    px: float,
    py: float,
    lookahead_dist: float,
    s_progress: float | None = None,
    s_cap: float | None = None,
):
    if geom.lens.size == 0:
        return float(geom.traj[0, 0]), float(geom.traj[0, 1]), 0, 0.0, 0.0, 0.0
    perim = geom.perim
    s_proj, _, _ = project_point_on_polyline_geom(geom, px, py)
    if geom.closed and s_progress is not None and perim > 1e-9:
        s_proj = align_arc_to_forward_progress(s_proj, float(s_progress), perim)
    elif not geom.closed and s_progress is not None:
        s_proj = builtins.max(float(s_proj), float(s_progress))
    s_lo = float(s_proj) + float(lookahead_dist)
    if s_cap is not None:
        s_lo = builtins.min(s_lo, float(s_cap))
    if not geom.closed:
        s_lo = builtins.min(s_lo, perim)
    elif s_cap is None:
        s_lo = s_lo % perim if perim > 1e-9 else 0.0
    lx, ly, mpc_idx = point_at_arc_length_geom(geom, s_lo)
    ref_h = tangent_heading_at_arc_length_geom(geom, s_lo)
    return lx, ly, int(mpc_idx), float(s_proj), float(s_lo), float(ref_h)


def forward_path_buffer(
    geom: PolylineGeom,
    px: float,
    py: float,
    buffer_size: int = 100,
    s_progress: float | None = None,
    advance_threshold_m: float = 10.0,
    s_cap: float | None = None,
) -> tuple[np.ndarray, int, float]:
    """
    Build a **local** open polyline: the next ``buffer_size`` waypoints along the stored
    path order from the boat's forward-progress position.

    Avoids ``nearest_waypoint`` on the full global loop (which can jump to the wrong
    leg). MPC should use ``next_wp_idx`` into this buffer (usually ``1``).

    Returns:
        local_traj: (buffer_size, 2)
        next_wp_idx: index into ``local_traj`` for the MPC horizon start
        s_aligned: arc length used for closed-loop progress tracking
    """
    buffer_size = max(2, int(buffer_size))
    traj = np.asarray(geom.traj, dtype=float)
    if geom.n < 2 or traj.shape[0] < 2:
        return traj[:, :2].copy(), 0, 0.0

    s_proj, _, _ = project_point_on_polyline_geom(geom, px, py)
    if geom.closed and s_progress is not None and geom.perim > 1e-9:
        s_proj = align_arc_to_forward_progress(s_proj, float(s_progress), geom.perim)
    elif not geom.closed and s_progress is not None:
        s_proj = builtins.max(float(s_proj), float(s_progress))

    if s_cap is not None and float(s_cap) > float(s_proj) + 1e-3:
        s_end = float(s_cap)
        span = builtins.max(s_end - float(s_proj), 1.0)
        out = np.zeros((buffer_size, 2), dtype=float)
        for k in range(buffer_size):
            frac = float(k) / float(builtins.max(buffer_size - 1, 1))
            s_k = float(s_proj) + span * frac
            lx, ly, _ = point_at_arc_length_geom(geom, s_k)
            out[k, 0] = lx
            out[k, 1] = ly
        dist0 = math.hypot(float(out[0, 0]) - float(px), float(out[0, 1]) - float(py))
        next_wp_idx = 1 if dist0 < float(advance_threshold_m) else 0
        if next_wp_idx >= buffer_size:
            next_wp_idx = buffer_size - 1
        return out, int(next_wp_idx), float(s_proj)

    _, _, idx0 = point_at_arc_length_geom(geom, s_proj)
    idx0 = int(idx0) % geom.n
    out = np.zeros((buffer_size, 2), dtype=float)
    for k in range(buffer_size):
        if geom.closed:
            j = (idx0 + k) % geom.n
        else:
            j = builtins.min(idx0 + k, geom.n - 1)
        out[k, 0] = float(traj[j, 0])
        out[k, 1] = float(traj[j, 1])

    dist0 = math.hypot(float(out[0, 0]) - float(px), float(out[0, 1]) - float(py))
    next_wp_idx = 1 if dist0 < float(advance_threshold_m) else 0
    if next_wp_idx >= buffer_size:
        next_wp_idx = buffer_size - 1
    return out, int(next_wp_idx), float(s_proj)
