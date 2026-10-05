import os
from typing import Optional

import numpy as np
from scipy.interpolate import splprep, splev
import matplotlib.pyplot as plt


# Path 7: open S (lead-in, 90° left, 180° right, 90° left, lead-out).
S_CURVE_RADIUS_M = 60.0
S_CURVE_LEAD_M = 80.0


def _resample_open_polyline_by_arclength(pts: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform arc-length samples on an open polyline ``pts`` (M, 2)."""
    pts = np.asarray(pts, dtype=float)
    if pts.shape[0] < 2:
        x0, y0 = float(pts[0, 0]), float(pts[0, 1])
        return np.full(N, x0), np.full(N, y0)
    edges = np.diff(pts, axis=0)
    lens = np.linalg.norm(edges, axis=1)
    total = float(np.sum(lens))
    if total < 1e-12:
        return np.full(N, float(pts[0, 0])), np.full(N, float(pts[0, 1]))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s_samples = np.linspace(0.0, total, N, endpoint=True)
    X_new = np.zeros(N)
    Y_new = np.zeros(N)
    for j, s in enumerate(s_samples):
        seg = int(np.searchsorted(cum, s, side="right") - 1)
        seg = max(0, min(seg, len(lens) - 1))
        L = float(lens[seg])
        t = 0.0 if L < 1e-12 else (s - cum[seg]) / L
        t = min(1.0, max(0.0, t))
        X_new[j] = (1.0 - t) * pts[seg, 0] + t * pts[seg + 1, 0]
        Y_new[j] = (1.0 - t) * pts[seg, 1] + t * pts[seg + 1, 1]
    return X_new, Y_new


def _s_curve_polyline(
    radius: float = S_CURVE_RADIUS_M,
    lead: float = S_CURVE_LEAD_M,
    n_arc: int = 36,
) -> np.ndarray:
    """Open S that starts/ends heading east: 90° left, 180° right, 90° left."""
    r = float(radius)
    lead = float(lead)
    n_q = max(8, int(n_arc))
    n_h = max(16, 2 * n_q)
    n_lead = max(2, int(np.ceil(lead / 5.0)))
    pts: list[np.ndarray] = []

    for i in range(n_lead):
        t = i / float(n_lead)
        pts.append(np.array([t * lead, 0.0], dtype=float))

    # Quarter left: (lead, 0) → (lead+R, R), heading north.
    c1 = np.array([lead, r], dtype=float)
    for a in np.linspace(-0.5 * np.pi, 0.0, n_q, endpoint=False):
        pts.append(c1 + r * np.array([np.cos(a), np.sin(a)]))

    # Half right: (lead+R, R) → (lead+3R, R) via (lead+2R, 2R), heading south.
    c2 = np.array([lead + 2.0 * r, r], dtype=float)
    for a in np.linspace(np.pi, 0.0, n_h, endpoint=False):
        pts.append(c2 + r * np.array([np.cos(a), np.sin(a)]))

    # Quarter left: (lead+3R, R) → (lead+4R, 0), heading east.
    c3 = np.array([lead + 4.0 * r, r], dtype=float)
    for a in np.linspace(np.pi, 1.5 * np.pi, n_q, endpoint=True):
        pts.append(c3 + r * np.array([np.cos(a), np.sin(a)]))

    x0, y0 = float(pts[-1][0]), float(pts[-1][1])
    for i in range(1, n_lead + 1):
        pts.append(np.array([x0 + i * (lead / float(n_lead)), y0], dtype=float))
    return np.asarray(pts, dtype=float)


def _s_curve_trajectory(N: int) -> tuple[np.ndarray, np.ndarray]:
    loop = _s_curve_polyline()
    return _resample_open_polyline_by_arclength(loop, N)


def _raised_cosine_s(length: float, amplitude: float, n: int = 500) -> np.ndarray:
    """Open S with zero end-slope: up-lobe then down-lobe, both 1-cos."""
    x = np.linspace(0.0, float(length), max(32, int(n)))
    half = 0.5 * float(length)
    amp = float(amplitude)
    y = np.empty_like(x)
    m = x <= half
    y[m] = 0.5 * amp * (1.0 - np.cos(2.0 * np.pi * x[m] / half))
    y[~m] = -0.5 * amp * (1.0 - np.cos(2.0 * np.pi * (x[~m] - half) / half))
    return np.column_stack([x, y])


def _raised_cosine_c(length: float, amplitude: float, n: int = 400) -> np.ndarray:
    """Single gentle hump, start/end heading east."""
    x = np.linspace(0.0, float(length), max(32, int(n)))
    y = 0.5 * float(amplitude) * (1.0 - np.cos(2.0 * np.pi * x / float(length)))
    return np.column_stack([x, y])


def _bspline_open(ctrl: np.ndarray, N: int, s: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    ctrl = np.asarray(ctrl, dtype=float)
    tck, u = splprep([ctrl[:, 0], ctrl[:, 1]], s=float(s), k=min(3, len(ctrl) - 1))
    u_new = np.linspace(float(u.min()), float(u.max()), int(N))
    return splev(u_new, tck)


def generate_global_trajectory(
    P1=[0.0, 0.0],
    P2=[100.0, 110.0]*2,
    P3=[300.0, 330.0]*2,
    P4=[550.0, 450.0]*2,
    P5=[600.0, 570.0]*2,  
    P6=[700.0, 550.0]*2,
    P7=[900.0, 750.0]*2,
    N: Optional[int] = None,
    path_selected: Optional[int] = None,
):
    # Paths 1–4: open B-splines. Path 7: tight S. Paths 8–12: gentler probes.
    # Path 13: open L corner (0,0)→(200,0)→(200,200). Unused ids 5–6 map to path 1.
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
    if Path_Selected in (5, 6):
        Path_Selected = 1

    match Path_Selected:
        case 1:
            P1 = [0.0, 0.0]
            P2 = [100.0, 110.0]
            P3 = [300.0, 330.0]
            P4 = [550.0, 450.0]
            P5 = [600.0, 570.0]
            P6 = [700.0, 550.0]
            P7 = [900.0, 450.0]
        case 2:
            P1 = [0.0, 0.0]
            P2 = [150.0, -100.0]
            P3 = [350.0, -150.0]
            P4 = [550.0, -100.0]
            P5 = [750.0, 0.0]
            P6 = [950.0, 60.0]
            P7 = [1150.0, 100.0]
        case 3:
            P1 = [0.0, 0.0]
            P2 = [100.0, 0.0]
            P3 = [300.0, 0.0]
            P4 = [500.0, 0.0]
            P5 = [700.0, 0.0]
            P6 = [900.0, 0.0]
            P7 = [1100.0, 0.0]
        case 4:
            P1 = [0.0, 0.0]
            P2 = [300.0, 200.0]
            P3 = [600.0, 140.0]
            P4 = [900.0, 20.0]
            P5 = [1200.0, 0.0]
            P6 = [1500.0, 20.0]
            P7 = [1800.0, 40.0]
        case 7 | 8 | 9 | 10 | 11 | 12 | 13:
            P1 = P2 = P3 = P4 = P5 = P6 = P7 = [0.0, 0.0]
        case _:
            P1 = [0.0, 0.0]
            P2 = [100.0, 110.0]
            P3 = [300.0, 330.0]
            P4 = [550.0, 450.0]
            P5 = [600.0, 570.0]
            P6 = [700.0, 550.0]
            P7 = [900.0, 750.0]

    if Path_Selected == 7:
        X_new, Y_new = _s_curve_trajectory(N)
        X = np.array([X_new[0], X_new[N // 4], X_new[N // 2], X_new[(3 * N) // 4], X_new[-1]])
        Y = np.array([Y_new[0], Y_new[N // 4], Y_new[N // 2], Y_new[(3 * N) // 4], Y_new[-1]])
    elif Path_Selected == 8:
        X_new, Y_new = _resample_open_polyline_by_arclength(
            _raised_cosine_s(720.0, 40.0), N
        )
        X, Y = X_new[:: max(1, N // 6)], Y_new[:: max(1, N // 6)]
    elif Path_Selected == 9:
        X_new, Y_new = _resample_open_polyline_by_arclength(
            _raised_cosine_s(680.0, 72.0), N
        )
        X, Y = X_new[:: max(1, N // 6)], Y_new[:: max(1, N // 6)]
    elif Path_Selected == 10:
        X_new, Y_new = _resample_open_polyline_by_arclength(
            _s_curve_polyline(radius=140.0, lead=100.0), N
        )
        X, Y = X_new[:: max(1, N // 6)], Y_new[:: max(1, N // 6)]
    elif Path_Selected == 11:
        ctrl = np.array(
            [
                [0.0, 0.0],
                [160.0, 8.0],
                [300.0, 45.0],
                [460.0, 20.0],
                [620.0, -35.0],
                [780.0, -15.0],
                [940.0, 25.0],
                [1080.0, 5.0],
            ],
            dtype=float,
        )
        X_new, Y_new = _bspline_open(ctrl, N, s=50.0)
        X, Y = ctrl[:, 0], ctrl[:, 1]
    elif Path_Selected == 12:
        X_new, Y_new = _resample_open_polyline_by_arclength(
            _raised_cosine_c(560.0, 80.0), N
        )
        X, Y = X_new[:: max(1, N // 6)], Y_new[:: max(1, N // 6)]
    elif Path_Selected == 13:
        # Open L: east then north. Dense samples keep the corner sharp.
        pts = np.array(
            [[0.0, 0.0], [200.0, 0.0], [200.0, 200.0]],
            dtype=float,
        )
        X_new, Y_new = _resample_open_polyline_by_arclength(pts, N)
        X, Y = pts[:, 0], pts[:, 1]
    else:
        X = np.array([P1[0], P2[0], P3[0], P4[0], P5[0], P6[0], P7[0]]) * 0.8
        Y = np.array([P1[1], P2[1], P3[1], P4[1], P5[1], P6[1], P7[1]]) * 0.8
        tck, u = splprep([X, Y], s=20)
        u_new = np.linspace(u.min(), u.max(), N)
        X_new, Y_new = splev(u_new, tck)

    trajectory = [(float(X_new[i]), float(Y_new[i])) for i in range(N)]
    return trajectory, X, Y


if __name__ == "__main__":
    traj, X, Y = generate_global_trajectory(path_selected=1, N=2000)
    X_t = [p[0] for p in traj]
    Y_t = [p[1] for p in traj]
    plt.plot(X_t, Y_t, "-", label="path")
    plt.gca().set_aspect("equal")
    plt.legend()
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Path 1")
    plt.show()
