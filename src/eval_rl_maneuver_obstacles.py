#!/usr/bin/env python3
"""Drop static discs on a trained-path and score FOLLOW vs RL clearance.

The v17 policy has no obstacle features, no OA reward, and LinearMPC has no
obstacle constraints. This is a diagnostic: do laterals happen to miss discs?
The plant does not collide; hits are geometric (distance < radius).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from eval_rl_maneuver_waypoints import PATH_NAMES, _make_env, _rollout
from path_guidance import point_at_arc_length_geom, tangent_heading_at_arc_length_geom


def _place_obstacles(geom, *, n: int, radius: float, seed: int) -> np.ndarray:
    """n discs on the path with small lateral jitter (path-blocking, not off to the side)."""
    rng = np.random.default_rng(int(seed))
    perim = max(float(geom.perim), 1.0)
    # Stay off the spawn and the very end.
    s0, s1 = 0.18 * perim, 0.78 * perim
    ss = np.linspace(s0, s1, max(1, int(n)))
    out = []
    for s in ss:
        px, py, _ = point_at_arc_length_geom(geom, float(s))
        th = float(tangent_heading_at_arc_length_geom(geom, float(s)))
        lat = float(rng.uniform(-6.0, 6.0))
        nx, ny = -np.sin(th), np.cos(th)
        out.append([px + lat * nx, py + lat * ny, float(radius)])
    return np.asarray(out, dtype=float)


def _clearance(xs, ys, obs: np.ndarray) -> dict:
    if not xs or obs.size == 0:
        return dict(min_clear_m=float("nan"), n_hits=0, hit_frac=0.0)
    xy = np.column_stack([np.asarray(xs, float), np.asarray(ys, float)])
    mins = []
    hits = 0
    for p in xy:
        d = np.hypot(obs[:, 0] - p[0], obs[:, 1] - p[1]) - obs[:, 2]
        mins.append(float(np.min(d)))
        if float(np.min(d)) < 0.0:
            hits += 1
    mins = np.asarray(mins, dtype=float)
    return dict(
        min_clear_m=float(np.min(mins)),
        n_hits=int(hits),
        hit_frac=float(hits) / max(len(mins), 1),
    )


def _plot(r: dict, obs: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="global path")
    ax.plot(r["xs"], r["ys"], "-", color="#d95f02", lw=1.6, label="boat")
    for i, (x, y, rad) in enumerate(obs):
        circ = Circle(
            (x, y),
            rad,
            facecolor="#e41a1c",
            edgecolor="#a50f15",
            alpha=0.28,
            lw=1.2,
            zorder=2,
            label="obstacle" if i == 0 else None,
        )
        ax.add_patch(circ)
        ax.plot(x, y, "x", color="#a50f15", ms=5, zorder=3)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "path %d  %s  wind %.0f°\nprogress %.0f%%  CTE %.1fm  |lat| %.1fm  "
        "min_clear %.1fm  hits %.0f%%"
        % (
            r.get("path_id", 1),
            r["label"],
            r["wind_deg"],
            100 * r["lap_progress"],
            r["cte_rms"],
            r["mean_abs_lat"],
            r.get("min_clear_m", float("nan")),
            100 * r.get("hit_frac", 0.0),
        )
    )
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save-dir", type=str, default="rl_models_path1_maneuver_wp_lookahead_v17")
    p.add_argument("--plot-dir", type=str, default=None)
    p.add_argument("--paths", type=str, default="1")
    p.add_argument("--winds", type=str, default="-135,-45")
    p.add_argument("--episode-seconds", type=float, default=800.0)
    p.add_argument("--n-waypoints", type=int, default=2)
    p.add_argument("--max-lat-m", type=float, default=25.0)
    p.add_argument("--ds-max-m", type=float, default=50.0)
    p.add_argument("--max-target-range-m", type=float, default=100.0)
    p.add_argument("--lookahead-m", type=str, default="80,150")
    p.add_argument("--n-obstacles", type=int, default=3)
    p.add_argument("--obstacle-radius-m", type=float, default=18.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--aw-lut-sail", dest="sail_mode", action="store_const", const="aw_lut")
    p.set_defaults(sail_mode="aw_lut")
    args = p.parse_args()
    args.lookahead_m = tuple(
        float(x.strip()) for x in str(args.lookahead_m).split(",") if x.strip()
    ) or (80.0, 150.0)

    save_dir = Path(args.save_dir)
    plot_dir = Path(args.plot_dir) if args.plot_dir else (save_dir / "maneuver_wp_eval_obstacles")
    plot_dir.mkdir(parents=True, exist_ok=True)
    winds = [float(x.strip()) for x in args.winds.split(",") if x.strip()]
    paths = [int(x.strip()) for x in args.paths.split(",") if x.strip()] or [1]

    probe = DummyVecEnv(
        [
            lambda: _make_env(
                winds[0],
                10.0,
                args.n_waypoints,
                args.max_lat_m,
                args.max_target_range_m,
                path_id=paths[0],
                sail_mode=args.sail_mode,
                ds_max_m=args.ds_max_m,
                lookahead_m=args.lookahead_m,
            )
        ]
    )
    vn = VecNormalize.load(str(save_dir / "vecnormalize.pkl"), probe)
    vn.training = False
    model = PPO.load(str(save_dir / "best" / "best_model.zip"), device="cpu")
    print("loaded", save_dir / "best" / "best_model.zip")

    rows = []
    for path_id in paths:
        env0 = _make_env(
            winds[0],
            20.0,
            args.n_waypoints,
            args.max_lat_m,
            args.max_target_range_m,
            path_id=path_id,
            sail_mode=args.sail_mode,
            ds_max_m=args.ds_max_m,
            lookahead_m=args.lookahead_m,
        )
        env0.reset()
        obs_xyr = _place_obstacles(
            env0._path_geom,
            n=int(args.n_obstacles),
            radius=float(args.obstacle_radius_m),
            seed=int(args.seed) + 100 * int(path_id),
        )
        env0.close()
        np.savetxt(
            plot_dir / ("path%d_obstacles.csv" % path_id),
            obs_xyr,
            header="x,y,radius",
            delimiter=",",
            comments="",
        )
        for wind in winds:
            for mode in ("follow", "policy"):
                pname = PATH_NAMES.get(path_id, "path%d" % path_id)
                print(
                    "=== path=%d (%s)  %s  wind=%.0f ===" % (path_id, pname, mode, wind),
                    flush=True,
                )
                r = _rollout(
                    mode,
                    wind,
                    float(args.episode_seconds),
                    args.n_waypoints,
                    args.max_lat_m,
                    model,
                    vn.obs_rms,
                    args.max_target_range_m,
                    path_id=path_id,
                    sail_mode=args.sail_mode,
                    ds_max_m=args.ds_max_m,
                    lookahead_m=args.lookahead_m,
                )
                clr = _clearance(r["xs"], r["ys"], obs_xyr)
                r.update(clr)
                print(
                    "  progress %.1f%%  cte=%.1fm  |lat|=%.1fm  min_clear=%.1fm  hits=%.1f%%"
                    % (
                        100 * r["lap_progress"],
                        r["cte_rms"],
                        r["mean_abs_lat"],
                        clr["min_clear_m"],
                        100 * clr["hit_frac"],
                    ),
                    flush=True,
                )
                stem = "path%d_%s_wind_%d" % (path_id, mode, int(wind))
                _plot(r, obs_xyr, plot_dir / ("%s.png" % stem))
                rows.append(
                    {
                        "label": mode,
                        "path_id": path_id,
                        "path_name": pname,
                        "wind_deg": wind,
                        "lap_progress": r["lap_progress"],
                        "cte_rms": r["cte_rms"],
                        "mean_abs_lat": r["mean_abs_lat"],
                        **clr,
                    }
                )

    (plot_dir / "results.json").write_text(json.dumps(rows, indent=2))
    lines = [
        "path  wind   mode            progress  cte   |lat|  min_clear  hit%",
        "-" * 72,
    ]
    for r in rows:
        lines.append(
            "%4d  %5.0f  %-10s  %7.1f%%  %6.1f  %5.1f  %8.1f  %5.1f"
            % (
                r["path_id"],
                r["wind_deg"],
                r["label"],
                100 * r["lap_progress"],
                r["cte_rms"],
                r["mean_abs_lat"],
                r["min_clear_m"],
                100 * r["hit_frac"],
            )
        )
    text = "\n".join(lines) + "\n"
    (plot_dir / "summary.txt").write_text(text)
    print(text)
    print("wrote", plot_dir / "summary.txt")


if __name__ == "__main__":
    main()
