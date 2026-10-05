#!/usr/bin/env python3
"""Regenerate IEEE plots from Inputs.csv (full or legacy format)."""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import numpy as np

from generate_global_traj import generate_global_trajectory
from plot_ieee_sim import generate_all, load_from_csv
from run import global_traj, plots_maneuvers
from sim_log_csv import load_sim_csv
from simulation import param_dict, TrueWind, pi, environment, WATER_CURRENT
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="Inputs.csv")
    p.add_argument("--path-id", type=int, default=1)
    p.add_argument("--append", default="_regen")
    args = p.parse_args()

    rec = load_sim_csv(args.csv)
    t, x, r, sail = rec["t"], rec["x"], rec["r"], rec["sail"]
    ref_heading = rec["ref_heading"]
    ref_points = rec["ref_points"]
    wind_log = rec["wind_log"].copy()
    aw_log = rec["aw_log"].copy()

    ws = float(param_dict["simulator"]["initial"].get("wind_strength", 5.0))
    wd = float(param_dict["simulator"]["initial"].get("wind_direction", 90.0)) * pi / 180.0
    if not np.isfinite(wind_log[:, 0]).any():
        wind_log[:, 0] = ws
        wind_log[:, 1] = wd * 180 / pi
    wind = TrueWind(ws * np.cos(wd), ws * np.sin(wd), ws, wd)

    traj = global_traj
    if args.path_id != 1:
        traj, _, _ = generate_global_trajectory(path_selected=args.path_id)

    if rec["legacy"]:
        print("Note: legacy CSV — velocities from differentiation; roll/pitch need a new run.py sim.")

    plots_maneuvers(
        t, x, r, sail, ref_heading, True,
        wind=wind, append=args.append, global_trajectory=traj,
        followed_ref_points=ref_points, wind_log=wind_log, apparent_wind_log=aw_log,
        water_current=environment[WATER_CURRENT],
    )
    traj_xy = np.asarray(traj, dtype=float)[:, :2]
    generate_all(load_from_csv(Path(args.csv), traj_xy), Path("figs/ieee"))
    print("Done -> figs/ieee/*%s.pdf/png and fig1_trajectory_tracking.*" % args.append)


if __name__ == "__main__":
    main()
