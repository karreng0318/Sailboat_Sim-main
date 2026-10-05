"""Simple waypoint helpers for the sailboat simulator.

Provides a tiny, dependency-light API to find the nearest or next
waypoint and compute a reference heading (radians) from current
position to the target waypoint.

Functions:
- nearest_waypoint(pos, waypoints, visited=None) -> (idx, (x,y))
- next_waypoint_index(pos, waypoints, current_idx=None, threshold=5.0)
- heading_to_point(pos, target) -> angle (radians, atan2(dy,dx))
- next_waypoint_and_heading(pos, waypoints, current_idx=None, threshold=5.0)

The code purposely avoids heavy dependencies; it uses only the
standard library and numpy (which the project already uses).
"""
from typing import Optional, Sequence, Set, Tuple
import math
import numpy as np


def nearest_waypoint(
	pos: Sequence[float],
	waypoints: Sequence[Tuple[float, float]],
	visited: Optional[Set[Tuple[float, float]]] = None,
) -> Tuple[int, Tuple[float, float]]:
	"""Closest waypoint by Euclidean distance.

	``visited``: if provided, waypoints whose ``(x,y)`` tuple is in this set are skipped.
	In ``run.py`` a global ``visited`` set is passed but **never written to**, so every
	timestep can pick the same geometric target again—there is no persistent
	"mark waypoint as done" behavior unless you ``visited.add(...)`` yourself.
	If every waypoint is skipped (bad caller), falls back to the plain nearest point.
	"""
	if len(waypoints) == 0:
		raise ValueError("waypoints list is empty")
	vis = visited if visited is not None else set()
	min_dist = float("inf")
	min_idx = -1
	for i, wp in enumerate(waypoints):
		dist = math.sqrt((wp[0] - pos[0]) ** 2 + (wp[1] - pos[1]) ** 2)
		if dist < min_dist and wp not in vis:
			min_dist = dist
			min_idx = i
	if min_idx < 0:
		for i, wp in enumerate(waypoints):
			dist = math.sqrt((wp[0] - pos[0]) ** 2 + (wp[1] - pos[1]) ** 2)
			if dist < min_dist:
				min_dist = dist
				min_idx = i
	return min_idx, (float(waypoints[min_idx][0]), float(waypoints[min_idx][1]))


def next_waypoint_index(pos: Sequence[float], waypoints: Sequence[Sequence[float]], current_idx: int = None, threshold: float = 5.0) -> int:
	"""Return an index for the next waypoint.

	Logic:
	- If current_idx is None, start at the nearest waypoint.
	- If the boat is within `threshold` meters of current waypoint,
	  advance to the next waypoint (wrap-around).
	- Otherwise return current_idx (or nearest if it was None).
	"""
	if len(waypoints) == 0:
		raise ValueError("waypoints list is empty")
	p = np.asarray(pos[:2], dtype=float)
	if current_idx is None:
		current_idx, _ = nearest_waypoint(pos, waypoints, None)
	cur_wp = np.asarray(waypoints[int(current_idx)], dtype=float)
	dist = float(np.linalg.norm(cur_wp - p))
	if dist < threshold:
		return (int(current_idx) + 1) % len(waypoints)
	return int(current_idx)


def heading_to_point(pos: Sequence[float], target: Sequence[float]) -> float:
	"""Return heading angle (radians) from pos to target using atan2(dy, dx).

	Angle is in radians in the range [-pi, pi].
	"""
	dx = float(target[0]) - float(pos[0])
	dy = float(target[1]) - float(pos[1])
	return math.atan2(dy, dx)


def next_waypoint_and_heading(pos: Sequence[float], waypoints: Sequence[Sequence[float]], current_idx: int = None, threshold: float = 5.0) -> Tuple[int, Tuple[float, float], float]:
	"""Return (target_index, target_waypoint, heading_radians).

	- target_index is chosen by calling next_waypoint_index (so if within
	  `threshold` of the current waypoint it advances).
	- heading is computed from current pos to the target waypoint.
	"""
	if len(waypoints) == 0:
		raise ValueError("waypoints list is empty")
	idx = next_waypoint_index(pos, waypoints, current_idx=current_idx, threshold=threshold)
	wp = waypoints[int(idx)]
	heading = heading_to_point(pos, wp)
	return int(idx), (float(wp[0]), float(wp[1])), float(heading)


if __name__ == "__main__":
	# quick smoke test
	wps = [(0, 0), (50, 0), (100, 50), (150, 100)]
	pos = (48.0, 1.5)
	idx, wp = nearest_waypoint(pos, wps, None)
	dist = math.hypot(pos[0] - wp[0], pos[1] - wp[1])
	print("nearest:", idx, wp, f"dist={dist:.2f}")
	next_idx = next_waypoint_index(pos, wps, current_idx=idx, threshold=5.0)
	print("next_idx (threshold 5.0):", next_idx)
	target_idx, target_wp, heading = next_waypoint_and_heading(pos, wps, current_idx=idx, threshold=5.0)
	print("target_idx, target_wp, heading(rad):", target_idx, target_wp, heading)

