"""
Shared guidance/reference computation for RL vs MPC alignment checks.

Both controllers should use the same polyline, lookahead distance, and progress rule
when compared fairly. This module exposes the two conventions side by side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from path_guidance import (
    PolylineGeom,
    forward_path_buffer,
    lookahead_polyline_target,
    point_at_arc_length_geom,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from mpc_linear_from_yaml import LinearMPCConfig, LinearMPCFromYAML


@dataclass
class GuidanceSnapshot:
    """Reference/target information at one instant."""

    cross_track_m: float
    s_proj_m: float
    s_lo_m: float
    lookahead_x: float
    lookahead_y: float
    ref_heading_rad: float
    next_wp_idx: int
    progress_rule: str


def _cross_track(geom: PolylineGeom, px: float, py: float) -> float:
    s, _, _ = project_point_on_polyline_geom(geom, px, py)
    nx, ny, _ = point_at_arc_length_geom(geom, s)
    return math.hypot(px - nx, py - ny)


def _nearest_wp_idx(traj: np.ndarray, px: float, py: float) -> int:
    d2 = (traj[:, 0] - px) ** 2 + (traj[:, 1] - py) ** 2
    return int(np.argmin(d2))


def rl_style_guidance(
    geom: PolylineGeom,
    px: float,
    py: float,
    speed: float,
    *,
    s_progress_monotonic: float | None,
) -> GuidanceSnapshot:
    """Convention in ``SailboatGymEnv._guidance_errors`` (open path: monotonic s_progress)."""
    la = max(10.0, float(speed) * 5.0)
    lx, ly, idx, s_proj, s_lo, ref_h = lookahead_polyline_target(
        geom, px, py, la, s_progress_monotonic
    )
    return GuidanceSnapshot(
        cross_track_m=_cross_track(geom, px, py),
        s_proj_m=s_proj,
        s_lo_m=s_lo,
        lookahead_x=lx,
        lookahead_y=ly,
        ref_heading_rad=ref_h,
        next_wp_idx=int(idx),
        progress_rule="rl_monotonic",
    )


def run_mpc_style_guidance(
    geom: PolylineGeom,
    traj: np.ndarray,
    px: float,
    py: float,
    speed: float,
    *,
    path_s_progress_raw: float | None = None,
) -> GuidanceSnapshot:
    """Convention in ``run.simulate`` before ``mpc_tracker.solve`` (raw projection s)."""
    la = max(10.0, float(speed) * 5.0)
    # run.py sets path_s_progress = s_proj after lookahead (instantaneous projection).
    s_proj, _, _ = project_point_on_polyline_geom(geom, px, py)
    lx, ly, idx, _, s_lo, ref_h = lookahead_polyline_target(geom, px, py, la, path_s_progress_raw)
    # open path: nearest waypoint index (no forward buffer on path 1)
    len_wp = int(traj.shape[0])
    wp = _nearest_wp_idx(traj, px, py)
    dist_wp = math.hypot(float(traj[wp, 0]) - px, float(traj[wp, 1]) - py)
    next_wp = (wp + 1) % len_wp if dist_wp < 10.0 else wp
    return GuidanceSnapshot(
        cross_track_m=_cross_track(geom, px, py),
        s_proj_m=float(s_proj),
        s_lo_m=s_lo,
        lookahead_x=lx,
        lookahead_y=ly,
        ref_heading_rad=ref_h,
        next_wp_idx=int(next_wp),
        progress_rule="run_simulate",
    )


def mpc_arclength_first_ref(
    mpc: LinearMPCFromYAML,
    traj: np.ndarray,
    state14: np.ndarray,
    environment,
    *,
    path_closed: bool,
    speed: float,
) -> tuple[float, float, float]:
    """First horizon reference (x, y, yaw) used inside ``LinearMPCFromYAML.solve``."""
    px, py = float(state14[0]), float(state14[1])
    s_start, _, _ = project_point_on_polyline_geom(
        prepare_polyline_geometry(traj, path_closed), px, py
    )
    x0 = mpc._extract_state_vector(state14, 8)
    xr = mpc._make_reference_states(
        traj,
        _nearest_wp_idx(traj, px, py),
        8,
        mpc.cfg.horizon,
        x0[2],
        s_path_start=s_start,
        path_closed=path_closed,
        speed_hint=max(0.5, speed),
        px=px,
        py=py,
        act_rudder=x0[6],
        act_sail=x0[7],
    )
    return float(xr[0, 0]), float(xr[1, 0]), float(xr[2, 0])


def mpc_aligned_obs_features(
    geom: PolylineGeom,
    traj: np.ndarray,
    state14: np.ndarray,
    environment,
    mpc: LinearMPCFromYAML,
    *,
    path_closed: bool,
    rudder_cmd: float,
    sail_cmd: float,
    max_rudder: float,
    max_sail: float,
    hull_speed: float,
) -> np.ndarray:
    """
    Observation vector using MPC-matched reference geometry (run.simulate progress rule)
    plus the first arclength horizon target the MPC optimizer tracks.
    """
    from simulation import TRUE_WIND, YAW, YAW_RATE, VEL_X, VEL_Y, calculate_apparent_wind

    px, py = float(state14[0]), float(state14[1])
    yaw = float(state14[YAW])
    speed = math.hypot(float(state14[VEL_X]), float(state14[VEL_Y]))
    g = run_mpc_style_guidance(geom, traj, px, py, speed, path_s_progress_raw=None)
    rx, ry, ryaw = mpc_arclength_first_ref(
        mpc, traj, state14, environment, path_closed=path_closed, speed=speed
    )
    bearing_mpc = wrap_pi(math.atan2(ry - py, rx - px) - yaw)
    dist_mpc = math.hypot(rx - px, ry - py)
    heading_err_mpc = wrap_pi(ryaw - yaw)
    bearing_la = wrap_pi(math.atan2(g.lookahead_y - py, g.lookahead_x - px) - yaw)
    dist_la = math.hypot(g.lookahead_x - px, g.lookahead_y - py)
    heading_err_la = wrap_pi(g.ref_heading_rad - yaw)

    wind = environment[TRUE_WIND]
    aw = calculate_apparent_wind(
        yaw, float(state14[VEL_X]), float(state14[VEL_Y]), wind, float(state14[6])
    )
    perim = max(geom.perim, 1e-6)
    wd = float(wind.direction)
    return np.array(
        [
            g.cross_track_m / 25.0,
            heading_err_la / math.pi,
            heading_err_mpc / math.pi,
            min(dist_la / 100.0, 5.0),
            math.sin(bearing_la),
            math.cos(bearing_la),
            min(dist_mpc / 100.0, 5.0),
            math.sin(bearing_mpc),
            math.cos(bearing_mpc),
            speed / max(hull_speed, 0.5),
            math.sin(yaw),
            math.cos(yaw),
            math.sin(float(aw.angle)),
            math.cos(float(aw.angle)),
            float(aw.speed) / max(float(wind.strength), 0.5),
            math.sin(wd),
            math.cos(wd),
            rudder_cmd / max_rudder,
            sail_cmd / max_sail,
            float(state14[YAW_RATE]) / 1.5,
        ],
        dtype=np.float32,
    )


def default_path1_mpc() -> LinearMPCFromYAML:
    """Hand-tuned arclength preset — not run.py default for path 1."""
    cfg = LinearMPCConfig(
        horizon=50,
        dt=0.1,
        reference_mode="arclength",
        Q_pos=80.0,
        Q_yaw=100.0,
        Q_vel=50.0,
        Q_act=100.0,
        R_control=10.0,
        R_delta=2.0,
    )
    return LinearMPCFromYAML(cfg)


def run_py_path1_mpc() -> LinearMPCFromYAML:
    """``run.py`` path 1 default: waypoint reference, YAML default Q weights."""
    return LinearMPCFromYAML(LinearMPCConfig(horizon=50, dt=0.1, reference_mode="waypoint"))


def mpc_forward_buffer_enabled(path_closed: bool) -> bool:
    """Mirror ``run.simulate`` ``_mpc_forward_buffer_enabled`` (auto = closed loop)."""
    import os

    mode = os.environ.get("SAILBOAT_MPC_FORWARD_BUFFER", "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    return bool(path_closed)


def mpc_forward_buffer_size() -> int:
    import os

    try:
        return max(2, int(os.environ.get("SAILBOAT_MPC_BUFFER_SIZE", "100")))
    except ValueError:
        return 100


def resolve_mpc_traj_and_wp(
    geom: PolylineGeom,
    traj: np.ndarray,
    px: float,
    py: float,
    *,
    path_closed: bool,
    s_progress: float | None = None,
    use_forward_buffer: bool | None = None,
    buffer_size: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """
    Trajectory slice + ``next_wp`` for ``LinearMPCFromYAML.solve``, matching ``run.simulate``.

    Closed loops use the forward waypoint buffer (not global nearest-waypoint).
    """
    if use_forward_buffer is None:
        use_forward_buffer = mpc_forward_buffer_enabled(path_closed)
    if buffer_size is None:
        buffer_size = mpc_forward_buffer_size()

    if path_closed and use_forward_buffer:
        local_traj, next_wp, s_buf = forward_path_buffer(
            geom, px, py, buffer_size, s_progress
        )
        return local_traj, int(next_wp), float(s_buf)

    g = run_mpc_style_guidance(geom, traj, px, py, 0.0, path_s_progress_raw=s_progress)
    return traj, int(g.next_wp_idx), float(g.s_proj_m)


def mpc_solve_args(
    cfg: LinearMPCConfig,
    geom: PolylineGeom,
    traj: np.ndarray,
    px: float,
    py: float,
    speed: float,
    *,
    path_closed: bool,
    s_progress: float | None = None,
    use_forward_buffer: bool | None = None,
) -> tuple[int, dict, np.ndarray, float]:
    """
    Waypoint index + kwargs + trajectory + aligned arc progress for ``LinearMPCFromYAML.solve``.

    For arclength mode, ``s_path_start`` must be the lookahead arc length ``s_lo``,
    not the raw projection ``s_proj`` (see ``run.py`` around the ``mpc_tracker.solve`` call).
    """
    traj_np, nwp, s_proj = resolve_mpc_traj_and_wp(
        geom,
        traj,
        px,
        py,
        path_closed=path_closed,
        s_progress=s_progress,
        use_forward_buffer=use_forward_buffer,
    )
    la = max(10.0, float(speed) * 5.0)
    _, _, _, _, s_lo, _ = lookahead_polyline_target(geom, px, py, la, s_progress)
    kw: dict = {"path_closed": path_closed, "speed_hint": max(0.5, float(speed))}
    if cfg.reference_mode == "arclength":
        kw["s_path_start"] = float(s_lo)
    return int(nwp), kw, traj_np, float(s_proj)
