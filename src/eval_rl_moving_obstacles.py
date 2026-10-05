#!/usr/bin/env python3
"""FOLLOW vs v17 against 5 scripted movers (one figure-8).

Policy has no OA. Plant does not collide. Hits are geometric.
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
from scripted_obstacles import make_five_obstacles, positions_at_times

DT = 0.1
COLORS = ("#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00")


def _clearance(xs, ys, movers, times) -> dict:
    if not xs:
        return dict(min_clear_m=float("nan"), n_hits=0, hit_frac=0.0)
    pos = positions_at_times(movers, times)
    hits = 0
    mins = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        d = np.hypot(pos[i, :, 0] - x, pos[i, :, 1] - y)
        clear = d - np.array([m.radius for m in movers])
        mins.append(float(np.min(clear)))
        if mins[-1] < 0.0:
            hits += 1
    return dict(
        min_clear_m=float(np.min(mins)),
        n_hits=int(hits),
        hit_frac=float(hits) / max(len(mins), 1),
    )


def _plot(r, movers, times, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    traj = r["traj"]
    ax.plot(traj[:, 0], traj[:, 1], "k--", alpha=0.35, lw=1, label="global path")
    ax.plot(r["xs"], r["ys"], "-", color="#d95f02", lw=1.6, label="boat")
    t_end = float(times[-1]) if len(times) else 200.0
    for i, ob in enumerate(movers):
        trail = ob.trail(t_end, dt=1.0)
        ax.plot(
            trail[:, 0],
            trail[:, 1],
            "-",
            color=COLORS[i % len(COLORS)],
            lw=1.1,
            alpha=0.55,
            label=ob.name,
        )
        x, y = ob.xy(t_end)
        ax.add_patch(
            Circle(
                (x, y),
                ob.radius,
                facecolor=COLORS[i % len(COLORS)],
                edgecolor="k",
                alpha=0.35,
                lw=0.8,
                zorder=3,
            )
        )
        ax.plot(x, y, "o", color=COLORS[i % len(COLORS)], ms=4, zorder=4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "path %d  %s  wind %.0f°  (5 movers, figure-8)\n"
        "progress %.0f%%  CTE %.1fm  |lat| %.1fm  min_clear %.1fm  hits %.0f%%"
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
    ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _preview(geom, movers, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    xy = np.asarray(geom.traj, dtype=float)
    ax.plot(xy[:, 0], xy[:, 1], "k--", alpha=0.4, lw=1.2, label="path")
    for i, ob in enumerate(movers):
        trail = ob.trail(200.0, dt=0.5)
        ax.plot(
            trail[:, 0],
            trail[:, 1],
            "-",
            color=COLORS[i],
            lw=2.0 if ob.kind == "figure8" else 1.3,
            label=ob.name,
        )
        x0, y0 = ob.xy(0.0)
        ax.add_patch(
            Circle((x0, y0), ob.radius, facecolor=COLORS[i], alpha=0.3, edgecolor="k")
        )
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title("5 scripted movers — red/orange tracks; figure-8 is the lemniscate")
    ax.legend(fontsize=8)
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
    p.add_argument("--obstacle-radius-m", type=float, default=14.0)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--preview-only", action="store_true")
    p.set_defaults(sail_mode="aw_lut")
    args = p.parse_args()
    args.lookahead_m = tuple(
        float(x.strip()) for x in str(args.lookahead_m).split(",") if x.strip()
    ) or (80.0, 150.0)

    save_dir = Path(args.save_dir)
    plot_dir = (
        Path(args.plot_dir) if args.plot_dir else (save_dir / "maneuver_wp_eval_moving_obs")
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    winds = [float(x.strip()) for x in args.winds.split(",") if x.strip()]
    paths = [int(x.strip()) for x in args.paths.split(",") if x.strip()] or [1]

    env0 = _make_env(
        winds[0],
        20.0,
        args.n_waypoints,
        args.max_lat_m,
        args.max_target_range_m,
        path_id=paths[0],
        sail_mode=args.sail_mode,
        ds_max_m=args.ds_max_m,
        lookahead_m=args.lookahead_m,
    )
    env0.reset()
    movers = make_five_obstacles(
        env0._path_geom, seed=int(args.seed), radius=float(args.obstacle_radius_m)
    )
    _preview(env0._path_geom, movers, plot_dir / "movers_preview.png")
    env0.close()
    print("wrote", plot_dir / "movers_preview.png")
    if args.preview_only:
        return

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
        envp = _make_env(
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
        envp.reset()
        movers = make_five_obstacles(
            envp._path_geom, seed=int(args.seed), radius=float(args.obstacle_radius_m)
        )
        envp.close()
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
                times = np.arange(len(r["xs"]), dtype=float) * DT
                clr = _clearance(r["xs"], r["ys"], movers, times)
                r.update(clr)
                print(
                    "  progress %.1f%%  min_clear=%.1fm  hits=%.1f%%  |lat|=%.1fm"
                    % (
                        100 * r["lap_progress"],
                        clr["min_clear_m"],
                        100 * clr["hit_frac"],
                        r["mean_abs_lat"],
                    ),
                    flush=True,
                )
                stem = "path%d_%s_wind_%d" % (path_id, mode, int(wind))
                _plot(r, movers, times, plot_dir / ("%s.png" % stem))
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
