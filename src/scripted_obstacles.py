"""Five scripted movers for OA diagnostics. One is a figure-8 (lemniscate).

These do not affect the plant. Positions are deterministic functions of time
so FOLLOW / RL can be scored after a rollout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from path_guidance import point_at_arc_length_geom, tangent_heading_at_arc_length_geom


@dataclass
class ScriptedObstacle:
    name: str
    radius: float
    kind: str
    cx: float
    cy: float
    ax: float
    ay: float
    omega: float
    phase: float
    hx: float = 1.0
    hy: float = 0.0

    def xy(self, t: float) -> tuple[float, float]:
        t = float(t)
        w = self.omega * t + self.phase
        if self.kind == "figure8":
            # Gerono lemniscate: x=a sin(ωt), y=(a/2) sin(2ωt) → a figure-8.
            return (
                self.cx + self.ax * math.sin(w),
                self.cy + 0.5 * self.ay * math.sin(2.0 * w),
            )
        if self.kind == "circle":
            return (
                self.cx + self.ax * math.cos(w),
                self.cy + self.ay * math.sin(w),
            )
        if self.kind == "patrol":
            u = math.sin(w)
            return (self.cx + self.ax * u * self.hx, self.cy + self.ay * u * self.hy)
        raise ValueError(self.kind)

    def trail(self, t_end: float, dt: float = 1.0) -> np.ndarray:
        ts = np.arange(0.0, max(t_end, dt), dt)
        return np.array([self.xy(float(t)) for t in ts], dtype=float)


def make_five_obstacles(geom, *, seed: int = 3, radius: float = 14.0) -> list[ScriptedObstacle]:
    """Place 5 movers across the middle of ``geom`` (path frame)."""
    perim = max(float(geom.perim), 1.0)
    stations = (0.22, 0.34, 0.46, 0.58, 0.70)
    pts = []
    for s_frac in stations:
        s = float(s_frac) * perim
        px, py, _ = point_at_arc_length_geom(geom, s)
        th = float(tangent_heading_at_arc_length_geom(geom, s))
        pts.append((px, py, th))

    # Slightly different sizes / rates so they do not lock in phase.
    return [
        ScriptedObstacle(
            name="figure8",
            radius=radius,
            kind="figure8",
            cx=pts[1][0],
            cy=pts[1][1],
            ax=42.0,
            ay=42.0,
            omega=2.0 * math.pi / 80.0,
            phase=0.0,
        ),
        ScriptedObstacle(
            name="circle_a",
            radius=radius,
            kind="circle",
            cx=pts[0][0],
            cy=pts[0][1],
            ax=28.0,
            ay=28.0,
            omega=2.0 * math.pi / 55.0,
            phase=0.4,
        ),
        ScriptedObstacle(
            name="patrol_along",
            radius=radius,
            kind="patrol",
            cx=pts[2][0],
            cy=pts[2][1],
            ax=55.0,
            ay=55.0,
            omega=2.0 * math.pi / 70.0,
            phase=1.1,
            hx=math.cos(pts[2][2]),
            hy=math.sin(pts[2][2]),
        ),
        ScriptedObstacle(
            name="patrol_across",
            radius=radius,
            kind="patrol",
            cx=pts[3][0],
            cy=pts[3][1],
            ax=40.0,
            ay=40.0,
            omega=2.0 * math.pi / 45.0,
            phase=2.2,
            hx=-math.sin(pts[3][2]),
            hy=math.cos(pts[3][2]),
        ),
        ScriptedObstacle(
            name="circle_b",
            radius=radius,
            kind="circle",
            cx=pts[4][0],
            cy=pts[4][1],
            ax=22.0,
            ay=22.0,
            omega=2.0 * math.pi / 40.0,
            phase=seed * 0.17,
        ),
    ]


def positions_at_times(
    obstacles: list[ScriptedObstacle], times: np.ndarray
) -> np.ndarray:
    """Shape (T, n_obs, 2)."""
    times = np.asarray(times, dtype=float).reshape(-1)
    out = np.zeros((times.size, len(obstacles), 2), dtype=float)
    for j, ob in enumerate(obstacles):
        for i, t in enumerate(times):
            out[i, j] = ob.xy(float(t))
    return out
