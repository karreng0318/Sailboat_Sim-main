"""Fixed global path plan: checkpoints spaced along the reference path.

Spacing is intended in the 10–50 m range so a local spline can connect
neighboring gates without large gaps.
"""

from __future__ import annotations

import numpy as np

from path_guidance import point_at_arc_length_geom, tangent_heading_at_arc_length_geom


def global_checkpoints(
    geom,
    *,
    spacing_m: float = 25.0,
    include_start: bool = True,
) -> np.ndarray:
    """
    Return checkpoints ``(N, 4)`` with columns ``[x, y, s, yaw]``.

    ``spacing_m`` is clamped to ``[10, 50]`` metres.
    """
    spacing = float(np.clip(float(spacing_m), 10.0, 50.0))
    perim = max(float(geom.perim), 1e-6)
    if include_start:
        ss = np.arange(0.0, perim + 0.5 * spacing, spacing, dtype=float)
        if ss.size == 0 or ss[-1] < perim - 1e-6:
            ss = np.append(ss, perim)
        else:
            ss[-1] = perim
    else:
        ss = np.arange(spacing, perim + 0.5 * spacing, spacing, dtype=float)
        if ss.size == 0 or abs(ss[-1] - perim) > 1e-3:
            ss = np.append(ss, perim)
        ss[-1] = perim
    # Deduplicate near-duplicates at the end.
    keep = [0]
    for i in range(1, len(ss)):
        if ss[i] - ss[keep[-1]] >= 0.5 * spacing or i == len(ss) - 1:
            keep.append(i)
    ss = ss[np.array(keep, dtype=int)]
    out = np.zeros((len(ss), 4), dtype=float)
    for i, s in enumerate(ss):
        x, y, _ = point_at_arc_length_geom(geom, float(s))
        yaw = tangent_heading_at_arc_length_geom(geom, float(s))
        out[i] = (x, y, float(s), float(yaw))
    return out


def nearest_checkpoint_index(checkpoints: np.ndarray, s: float, *, ahead: bool = True) -> int:
    """Index of checkpoint at/after arc ``s`` (or nearest if ``ahead=False``)."""
    cps = np.asarray(checkpoints, dtype=float)
    if cps.size == 0:
        return 0
    ss = cps[:, 2]
    if ahead:
        idx = int(np.searchsorted(ss, float(s), side="left"))
        return min(idx, len(ss) - 1)
    return int(np.argmin(np.abs(ss - float(s))))
