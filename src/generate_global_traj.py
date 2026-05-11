import os
from typing import Optional

import numpy as np
from scipy.interpolate import make_interp_spline, splprep, splev
import matplotlib.pyplot as plt
from trajectory import*
import math

# Closed-loop diamond (control polygon); used when Path_Selected == 5.
# Vertices (5 rows): (0,0) -> (250,500) -> (500,500) -> (250,-500) -> (0,0) [closed].
# The simulator reference is **not** these rows alone: ``generate_global_trajectory(..., N=…)``
# produces **N** points spaced uniformly by arc length along that polyline (default ``N`` from env
# ``SAILBOAT_TRAJ_POINTS`` or 10000).
DIAMOND_LOOP_XY = np.array(
    [
        [0.0, 0.0],
        [250.0, 500.0],
        [500.0, 500.0],
        [250.0, -500.0],
        [0.0, 0.0],
    ],
    dtype=float,
)


def _closed_polyline_arc_length_sample(xy_closed: np.ndarray, N: int):
    """
    Sample ``N`` points uniformly by arc length along a closed polyline (first vertex = last).
    Returns arrays X_new, Y_new of length ``N``.
    """
    xy = np.asarray(xy_closed, dtype=float)
    edges = np.diff(xy, axis=0)
    lens = np.sqrt(np.sum(edges**2, axis=1))
    total = float(np.sum(lens))
    if total < 1e-12:
        X_new = np.full(N, xy[0, 0])
        Y_new = np.full(N, xy[0, 1])
        return X_new, Y_new
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s_samples = np.linspace(0.0, total, N, endpoint=False)
    X_new = np.zeros(N)
    Y_new = np.zeros(N)
    for j, s in enumerate(s_samples):
        seg = int(np.searchsorted(cum, s, side="right") - 1)
        seg = max(0, min(seg, len(lens) - 1))
        L = lens[seg]
        if L < 1e-12:
            t = 0.0
        else:
            t = (s - cum[seg]) / L
        X_new[j] = (1.0 - t) * xy[seg, 0] + t * xy[seg + 1, 0]
        Y_new[j] = (1.0 - t) * xy[seg, 1] + t * xy[seg + 1, 1]
    return X_new, Y_new


def generate_global_trajectory(
    P1= [0.0, 0.0],
    P2= [100.0, 110.0],
    P3=[300.0, 330.0],
    P4=[550.0, 450.0],
    P5=[600.0, 570.0],
    P6=[700.0, 550.0],
    P7=[900.0, 750.0],
    N: Optional[int] = None,
    path_selected: Optional[int] = None,
):
    # Paths 1–4: legacy open B-splines. Path 5: closed diamond polyline
    # (0,0)→(250,500)→(500,500)→(250,-500)→(0,0), uniformly sampled by arc length.
    # Select via ``path_selected=5`` or env ``SAILBOAT_PATH_ID=5`` (argument overrides env).
    # Number of reference samples: ``N`` or env ``SAILBOAT_TRAJ_POINTS`` (default 10000).
    if N is None:
        try:
            N = int(os.environ.get("SAILBOAT_TRAJ_POINTS", "10000"))
        except ValueError:
            N = 10000
    N = max(8, min(int(N), 500_000))
    if path_selected is not None:
        Path_Selected = int(path_selected)
    else:
        Path_Selected = int(os.environ.get("SAILBOAT_PATH_ID", "1"))
    match Path_Selected:
        case 1:
            P1= [0.0, 0.0]
            P2= [100.0, 110.0]
            P3=[300.0, 330.0]
            P4=[550.0, 450.0]
            P5=[600.0, 570.0]
            P6=[700.0, 550.0]
            P7=[900.0, 750.0]
        case 2:
            P1= [0.0, 0.0]
            P2= [150.0, -100.0]
            P3=[350.0, -150.0]
            P4=[550.0, -100.0]
            P5=[750.0, 0.0]
            P6=[950.0, 60.0]
            P7=[1150.0, 100.0]
        case 3:
            P1= [0.0, 0.0]
            P2= [100.0, 0.0]
            P3=[300.0, 0.0]
            P4=[500.0, 0.0]
            P5=[700.0, 0.0]
            P6=[900.0, 0.0]
            P7=[1100.0, 0.0]
        case 4:
            P1= [0.0, 0.0]
            P2= [300.0, 200.0]
            P3=[600.0, 140.0]
            P4=[900.0, 20.0]
            P5=[1200.0, 0.0]
            P6=[1500.0, 20.0]
            P7=[1800.0, 40.0]
        case 5:
            # Closed diamond: handled below (periodic spline through DIAMOND_LOOP_XY).
            P1 = P2 = P3 = P4 = P5 = P6 = P7 = [0.0, 0.0]
        case _:
            P1= [0.0, 0.0]
            P2= [100.0, 110.0]
            P3=[300.0, 330.0]
            P4=[550.0, 450.0]
            P5=[600.0, 570.0]
            P6=[700.0, 550.0]
            P7=[900.0, 750.0]
    if Path_Selected == 5:
        X = DIAMOND_LOOP_XY[:, 0].copy()
        Y = DIAMOND_LOOP_XY[:, 1].copy()
        X_new, Y_new = _closed_polyline_arc_length_sample(DIAMOND_LOOP_XY, N)
    else:
        X = np.array([ P1[0], P2[0], P3[0],P4[0], P5[0], P6[0],P7[0]])*0.8
        Y = np.array([P1[1], P2[1], P3[1], P4[1], P5[1], P6[1],P7[1]])*0.8
        tck, u = splprep([X, Y], s=20)
        u_new = np.linspace(u.min(), u.max(), N)
        X_new, Y_new = splev(u_new, tck)
    trajectory = []
    for i in range(N):
        waypoint = (X_new[i], Y_new[i])
        trajectory.append(waypoint)
    """
    for i in range(N):
        waypoint = (X_new[N-1-i], -Y_new[N-1-i])
        trajectory.append(waypoint)"""
    
    return trajectory,X,Y

if __name__ == "__main__":
    traj,X,Y = generate_global_trajectory()
    X_t = []
    Y_t = []
    for point in traj:
        X_t.append(point[0])
        Y_t.append(point[1])


    plt.plot(X_t, Y_t, label='Trajectory')
    plt.scatter(X, Y, color='red', label='Control Points')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Generated Global Trajectory')
    plt.show()