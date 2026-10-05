#!/usr/bin/env python3
"""
Generate IEEE-style publication figures from ``run.py`` MPC simulation.

Outputs (PDF + PNG, 300 dpi):
  fig1_trajectory_tracking  — path, cross-track, heading, speed
  fig2_control_inputs       — rudder and sail
  fig3_wind_kinematics      — true/apparent wind, velocities
  fig4_attitude             — roll, pitch, yaw rate
  fig5_combined             — 3×2 overview for papers

Usage:
  PYTHONPATH=src python src/plot_ieee_sim.py
  PYTHONPATH=src python src/plot_ieee_sim.py --path-id 1 --t-end 400 --wind-deg 90
  PYTHONPATH=src python src/plot_ieee_sim.py --from-csv Inputs.csv --traj-path 1
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_global_traj import generate_global_trajectory
from ieee_plot_style import COL_DOUBLE, COL_SINGLE, apply_ieee_style, panel_label
from path_guidance import (
    infer_polyline_closed,
    prepare_polyline_geometry,
    project_point_on_polyline_geom,
    tangent_heading_at_arc_length_geom,
    wrap_pi,
)
from sim_log_csv import load_sim_csv


@dataclass
class SimRecord:
    t: np.ndarray
    px: np.ndarray
    py: np.ndarray
    yaw: np.ndarray
    yaw_rate: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    rudder_rad: np.ndarray
    sail_rad: np.ndarray
    ref_heading: np.ndarray
    ref_xy: np.ndarray | None
    traj_xy: np.ndarray
    wind_strength: np.ndarray
    wind_dir_deg: np.ndarray
    aw_speed: np.ndarray
    aw_angle_rad: np.ndarray
    cross_track: np.ndarray
    meta: dict


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)


def _speed_series(rec: SimRecord) -> np.ndarray:
    spd = np.hypot(rec.vx, rec.vy)
    if float(np.nanmax(spd)) < 1e-6 and rec.t.shape[0] > 1:
        dt = np.diff(rec.t)
        dt = np.where(dt < 1e-9, np.nan, dt)
        spd = np.zeros(rec.t.shape[0], dtype=float)
        spd[1:] = np.hypot(np.diff(rec.px) / dt, np.diff(rec.py) / dt)
        if rec.t.shape[0] > 1:
            spd[0] = spd[1]
    return spd


def _heading_error_series(rec: SimRecord) -> np.ndarray:
    """Reference heading minus yaw [rad], wrapped to (-pi, pi]."""
    n = rec.yaw.shape[0]
    he = np.zeros(n, dtype=float)

    if np.nanmax(np.abs(rec.ref_heading)) > 1e-9:
        for i in range(n):
            he[i] = wrap_pi(float(rec.ref_heading[i]) - float(rec.yaw[i]))
        return he

    if rec.ref_xy is not None and np.nanmax(np.abs(rec.ref_xy)) > 1e-3:
        for i in range(n):
            dx = float(rec.ref_xy[i, 0]) - float(rec.px[i])
            dy = float(rec.ref_xy[i, 1]) - float(rec.py[i])
            if math.hypot(dx, dy) > 1e-3:
                ref_h = math.atan2(dy, dx)
                he[i] = wrap_pi(ref_h - float(rec.yaw[i]))
        return he

    geom = prepare_polyline_geometry(rec.traj_xy, infer_polyline_closed(rec.traj_xy))
    for i in range(n):
        s_near, _, _ = project_point_on_polyline_geom(geom, float(rec.px[i]), float(rec.py[i]))
        ref_h = tangent_heading_at_arc_length_geom(geom, s_near)
        he[i] = wrap_pi(ref_h - float(rec.yaw[i]))
    return he


def _sim_record_from_log(
    log: dict,
    traj_xy: np.ndarray,
    *,
    meta: dict | None = None,
) -> SimRecord:
    from simulation import POS_X, POS_Y, YAW, VEL_X, VEL_Y, ROLL, PITCH, YAW_RATE

    x = log["x"]
    t = log["t"]
    ref_points = log["ref_points"]
    wind_log = log["wind_log"]
    aw_log = log["aw_log"]
    geom = prepare_polyline_geometry(traj_xy, infer_polyline_closed(traj_xy))
    return SimRecord(
        t=t,
        px=x[POS_X, :],
        py=x[POS_Y, :],
        yaw=x[YAW, :],
        yaw_rate=x[YAW_RATE, :],
        vx=x[VEL_X, :],
        vy=x[VEL_Y, :],
        roll=x[ROLL, :],
        pitch=x[PITCH, :],
        rudder_rad=log["r"],
        sail_rad=log["sail"],
        ref_heading=log["ref_heading"],
        ref_xy=ref_points if np.any(np.abs(ref_points)) else None,
        traj_xy=traj_xy,
        wind_strength=wind_log[:, 0],
        wind_dir_deg=wind_log[:, 1],
        aw_speed=aw_log[:, 0],
        aw_angle_rad=aw_log[:, 1],
        cross_track=_cross_track_series(geom, x[POS_X, :], x[POS_Y, :]),
        meta=meta or {},
    )


def _cross_track_series(geom, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    ct = np.zeros(px.shape[0], dtype=float)
    for i in range(px.shape[0]):
        _, si, u = project_point_on_polyline_geom(geom, float(px[i]), float(py[i]))
        sj = int(geom.sj_idx[si])
        ax, ay = float(geom.traj[si, 0]), float(geom.traj[si, 1])
        bx, by = float(geom.traj[sj, 0]), float(geom.traj[sj, 1])
        qx = ax + float(u) * (bx - ax)
        qy = ay + float(u) * (by - ay)
        ct[i] = math.hypot(float(px[i]) - qx, float(py[i]) - qy)
    return ct


def run_mpc_simulation(
    *,
    path_id: int = 1,
    t_end: float = 400.0,
    wind_strength: float | None = None,
    wind_deg: float | None = None,
    traj_points: int = 2000,
) -> SimRecord:
    """Run ``run.simulate`` with MPC and log all channels for plotting."""
    import run as simrun
    import mpc_linear_from_yaml as mpc_yaml
    from simulation import (
        POS_X,
        POS_Y,
        ROLL,
        PITCH,
        YAW,
        YAW_RATE,
        VEL_X,
        VEL_Y,
        TRUE_WIND,
        RUDDER_ANGLE,
        SAIL_ANGLE,
        SAIL_STATE,
        YAW_TIMECONSTANT,
        TrueWind,
        actor_dynamics,
        param_dict,
        pi,
    )

    traj, _, _ = generate_global_trajectory(path_selected=path_id, N=traj_points)
    traj_xy = np.asarray(traj, dtype=float)[:, :2]

    try:
        ws = float(
            wind_strength
            if wind_strength is not None
            else param_dict["simulator"]["initial"].get("wind_strength", 5.0)
        )
        wd_deg = float(
            wind_deg
            if wind_deg is not None
            else param_dict["simulator"]["initial"].get("wind_direction", 90.0)
        )
    except Exception:
        ws, wd_deg = 5.0, 90.0
    wd = wd_deg * pi / 180.0
    wind = TrueWind(ws * np.cos(wd), ws * np.sin(wd), ws, wd)

    n_states = 14 if actor_dynamics else 12
    sampletime = 0.1
    sail_sampletime = 0.5
    N_steps = int(t_end / sampletime)

    x0 = np.zeros(n_states)
    if traj_xy.shape[0] >= 2:
        x0[POS_X] = float(traj_xy[0, 0])
        x0[POS_Y] = float(traj_xy[0, 1])
        dx = float(traj_xy[1, 0]) - x0[POS_X]
        dy = float(traj_xy[1, 1]) - x0[POS_Y]
        if math.hypot(dx, dy) > 1e-6:
            x0[YAW] = math.atan2(dy, dx)
    if actor_dynamics:
        x0[SAIL_STATE] = 48 * pi / 180

    x, t, r, sail, ref_heading = simrun.init_data_arrays(n_states, N_steps, x0)
    integrator, _ = simrun.init_integrator(x0, sampletime)
    controller2 = simrun.heading_controller(sampletime)
    Q = np.diag(np.array([1e-1, 100.0, 25.0], dtype=float)) * 0.001
    r_mat = np.array([[1000.0]], dtype=float)
    controller2.calculate_controller_params(YAW_TIMECONSTANT, Q=Q, r=r_mat)

    simrun.environment[SAIL_ANGLE] = 0.0
    simrun.environment[RUDDER_ANGLE] = 0.0
    simrun.environment[TRUE_WIND] = wind

    mpc_cfg = mpc_yaml.LinearMPCConfig(horizon=50, dt=sampletime, reference_mode="waypoint")
    mpc_tracker = mpc_yaml.LinearMPCFromYAML(mpc_cfg)

    def sail_schedule():
        arr = np.ones(N_steps + 1)
        arr[: int(30 / sampletime)] = 48 * pi / 180
        arr[int(30 / sampletime) :] = 41 * pi / 180
        return arr

    ref_points = np.zeros((N_steps + 1, 2))
    wind_log = np.zeros((N_steps + 1, 2))
    aw_log = np.zeros((N_steps + 1, 2))

    x, t, _, _, _, sail, r, _ = simrun.simulate(
        N_steps,
        x,
        t,
        r,
        sail,
        simrun.environment,
        controller2,
        integrator,
        sampletime,
        sail_sampletime,
        traj,
        wind,
        sail_schedule(),
        None,
        None,
        False,
        mpc_tracker,
        ref_heading,
        ref_points,
        wind_log_arr=wind_log,
        apparent_wind_log_arr=aw_log,
    )

    geom = prepare_polyline_geometry(traj_xy, infer_polyline_closed(traj_xy))
    px, py = x[POS_X, :], x[POS_Y, :]
    ct = _cross_track_series(geom, px, py)

    return SimRecord(
        t=t,
        px=px,
        py=py,
        yaw=x[YAW, :],
        yaw_rate=x[YAW_RATE, :],
        vx=x[VEL_X, :],
        vy=x[VEL_Y, :],
        roll=x[ROLL, :],
        pitch=x[PITCH, :],
        rudder_rad=r,
        sail_rad=sail,
        ref_heading=ref_heading,
        ref_xy=ref_points,
        traj_xy=traj_xy,
        wind_strength=wind_log[:, 0],
        wind_dir_deg=wind_log[:, 1],
        aw_speed=aw_log[:, 0],
        aw_angle_rad=aw_log[:, 1],
        cross_track=ct,
        meta=dict(path_id=path_id, t_end=t_end, wind_strength=ws, wind_deg=wd_deg),
    )


def load_from_csv(csv_path: Path, traj_xy: np.ndarray) -> SimRecord:
    """Build a :class:`SimRecord` from ``Inputs.csv`` (full or legacy format)."""
    log = load_sim_csv(csv_path)
    meta = dict(source=str(csv_path))
    if log.get("legacy"):
        meta["legacy"] = True
    return _sim_record_from_log(log, traj_xy, meta=meta)


def plot_fig1_trajectory(rec: SimRecord, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(COL_DOUBLE, COL_DOUBLE * 0.62))
    spd = _speed_series(rec)
    he = _heading_error_series(rec)

    ax = axes[0, 0]
    ax.plot(rec.traj_xy[:, 0], rec.traj_xy[:, 1], "k--", lw=1.0, label="Reference")
    ax.plot(rec.px, rec.py, color="#1f77b4", lw=1.1, label="Boat")
    if rec.ref_xy is not None and np.any(rec.ref_xy):
        ax.plot(rec.ref_xy[:, 0], rec.ref_xy[:, 1], ":", color="#ff7f0e", lw=0.9, alpha=0.8, label="Lookahead")
    ax.scatter(rec.px[0], rec.py[0], s=18, c="g", zorder=5, label="Start")
    ax.scatter(rec.px[-1], rec.py[-1], s=18, c="r", zorder=5, label="End")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", ncol=2)
    panel_label(ax, "a")

    ax = axes[0, 1]
    ax.plot(rec.t, rec.cross_track, color="#d62728")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-track error (m)")
    panel_label(ax, "b")

    ax = axes[1, 0]
    ax.plot(rec.t, np.rad2deg(he), color="#2ca02c")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Heading error (deg)")
    panel_label(ax, "c")

    ax = axes[1, 1]
    ax.plot(rec.t, spd, color="#9467bd", label="$|v|$")
    ax.plot(rec.t, rec.vx, color="#8c564b", alpha=0.8, label="$v_x$")
    ax.plot(rec.t, rec.vy, color="#17becf", alpha=0.8, label="$v_y$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.legend(loc="best", ncol=3)
    panel_label(ax, "d")

    fig.suptitle("Trajectory tracking performance", fontsize=10, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_trajectory_tracking")


def plot_fig2_controls(rec: SimRecord, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(COL_SINGLE, COL_SINGLE * 1.35), sharex=True)
    axes[0].plot(rec.t, np.rad2deg(rec.rudder_rad), color="#1f77b4")
    axes[0].set_ylabel("Rudder (deg)")
    panel_label(axes[0], "a")
    axes[1].plot(rec.t, np.rad2deg(rec.sail_rad), color="#ff7f0e")
    axes[1].set_ylabel("Sail (deg)")
    axes[1].set_xlabel("Time (s)")
    panel_label(axes[1], "b")
    fig.suptitle("Control inputs", fontsize=10, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_control_inputs")


def plot_fig3_wind(rec: SimRecord, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(COL_DOUBLE, COL_DOUBLE * 0.58), sharex="col")
    has_wind = bool(np.max(rec.wind_strength) > 1e-6)

    ax = axes[0, 0]
    if has_wind:
        ax.plot(rec.t, rec.wind_strength, color="#2ca02c", label="True wind")
    ax.set_ylabel("Wind speed (m/s)")
    panel_label(ax, "a")

    ax = axes[0, 1]
    if has_wind:
        ax.plot(rec.t, rec.aw_speed, color="#9467bd", label="Apparent wind")
    ax.set_ylabel("Apparent wind (m/s)")
    panel_label(ax, "b")

    ax = axes[1, 0]
    if has_wind:
        ax.plot(rec.t, rec.wind_dir_deg, color="#2ca02c")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("True wind dir. (deg)")
    panel_label(ax, "c")

    ax = axes[1, 1]
    if has_wind:
        ax.plot(rec.t, np.rad2deg(rec.aw_angle_rad), color="#9467bd")
    else:
        ax.text(0.5, 0.5, "Wind data unavailable\n(run simulation mode)", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Apparent wind dir. (deg)")
    panel_label(ax, "d")

    fig.suptitle("Wind conditions", fontsize=10, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_wind_kinematics")


def plot_fig4_attitude(rec: SimRecord, out_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(COL_SINGLE, COL_SINGLE * 1.9), sharex=True)
    axes[0].plot(rec.t, np.rad2deg(rec.roll), color="#1f77b4")
    axes[0].set_ylabel("Roll (deg)")
    panel_label(axes[0], "a")
    axes[1].plot(rec.t, np.rad2deg(rec.pitch), color="#ff7f0e")
    axes[1].set_ylabel("Pitch (deg)")
    panel_label(axes[1], "b")
    axes[2].plot(rec.t, np.rad2deg(rec.yaw_rate), color="#2ca02c")
    axes[2].set_ylabel("Yaw rate (deg/s)")
    axes[2].set_xlabel("Time (s)")
    panel_label(axes[2], "c")
    fig.suptitle("Attitude and yaw rate", fontsize=10, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig4_attitude")


def plot_fig5_combined(rec: SimRecord, out_dir: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(COL_DOUBLE, COL_DOUBLE * 0.95))
    spd = _speed_series(rec)

    ax = axes[0, 0]
    ax.plot(rec.traj_xy[:, 0], rec.traj_xy[:, 1], "k--", lw=0.9)
    ax.plot(rec.px, rec.py, color="#1f77b4", lw=1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    panel_label(ax, "a")

    ax = axes[0, 1]
    ax.plot(rec.t, rec.cross_track, color="#d62728")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cross-track (m)")
    panel_label(ax, "b")

    ax = axes[1, 0]
    ax.plot(rec.t, np.rad2deg(rec.rudder_rad), color="#1f77b4")
    ax.set_ylabel("Rudder (deg)")
    panel_label(ax, "c")

    ax = axes[1, 1]
    ax.plot(rec.t, np.rad2deg(rec.sail_rad), color="#ff7f0e")
    ax.set_ylabel("Sail (deg)")
    panel_label(ax, "d")

    ax = axes[2, 0]
    ax.plot(rec.t, rec.wind_strength, color="#2ca02c", label="True")
    ax.plot(rec.t, rec.aw_speed, color="#9467bd", alpha=0.85, label="Apparent")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Wind speed (m/s)")
    ax.legend(fontsize=7)
    panel_label(ax, "e")

    ax = axes[2, 1]
    ax.plot(rec.t, spd, color="#9467bd")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Boat speed (m/s)")
    panel_label(ax, "f")

    m = rec.meta
    title = "Path %s, $t_{end}$=%.0f s" % (m.get("path_id", "?"), m.get("t_end", rec.t[-1]))
    if "wind_deg" in m:
        title += ", wind %.0f° @ %.1f m/s" % (m["wind_deg"], m["wind_strength"])
    fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_combined_overview")


def generate_all(rec: SimRecord, out_dir: Path) -> None:
    apply_ieee_style()
    plot_fig1_trajectory(rec, out_dir)
    plot_fig2_controls(rec, out_dir)
    plot_fig3_wind(rec, out_dir)
    plot_fig4_attitude(rec, out_dir)
    plot_fig5_combined(rec, out_dir)
    print("IEEE figures saved ->", out_dir.resolve())


def main():
    p = argparse.ArgumentParser(description="IEEE-style simulation figures.")
    p.add_argument("--out-dir", type=str, default="figs/ieee")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--t-end", type=float, default=400.0)
    p.add_argument("--wind-deg", type=float, default=None)
    p.add_argument("--wind-strength", type=float, default=None)
    p.add_argument("--traj-points", type=int, default=2000)
    p.add_argument("--from-csv", type=str, default=None, help="Use existing Inputs.csv (partial channels)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.from_csv:
        traj, _, _ = generate_global_trajectory(path_selected=args.path_id, N=args.traj_points)
        traj_xy = np.asarray(traj, dtype=float)[:, :2]
        rec = load_from_csv(Path(args.from_csv), traj_xy)
    else:
        os.environ["SAILBOAT_PATH_ID"] = str(args.path_id)
        rec = run_mpc_simulation(
            path_id=args.path_id,
            t_end=args.t_end,
            wind_deg=args.wind_deg,
            wind_strength=args.wind_strength,
            traj_points=args.traj_points,
        )
    generate_all(rec, out_dir)


if __name__ == "__main__":
    main()
