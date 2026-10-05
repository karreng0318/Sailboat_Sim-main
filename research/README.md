# Path 1 research

## Saved BEST (current champion)

**`rl_models_path1_maneuver_wp_BEST`** → `rl_models_path1_maneuver_wp_smooth_v7`

See `rl_models_path1_maneuver_wp_BEST.md`. Re-eval:

```bash
bash scripts/run_rl_maneuver_waypoints_best.sh
```

Prior comparison point: **`rl_models_path1_maneuver_wp_BASELINE`** → `multi_v5`
(`rl_models_path1_maneuver_wp_BASELINE.md`).

## Working baseline (bookmark)

**`rl_models_path1_maneuver_wp_BASELINE`** → `rl_models_path1_maneuver_wp_multi_v5`

Frozen comparison point (2 WP, multi-wind −135/−45/−90). See
`rl_models_path1_maneuver_wp_BASELINE.md`. Eval:

```bash
bash scripts/run_rl_maneuver_waypoints_baseline.sh
```

## Active: RL free waypoints (follow / tack / jibe) → spline → MPC

Correct hierarchy (RL does **not** skip global gates):

```text
Global path (reference only)
  → RL outputs 2 waypoints as (Δs, lateral)  [lat≈0 follow; |lat| large = tack/jibe corridor]
  → Catmull-Rom (+ yaw-rate limit) → ~10-pt (x,y,yaw,vx,r)
  → LinearMPC tracks
```

Ablation **follow** = zero lateral (stay on path). Successor train (vs BASELINE):

```bash
bash scripts/run_rl_maneuver_waypoints_smooth_v7.sh
EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_smooth_v7.sh
```

## Prior: RL free waypoints scripts

```bash
bash scripts/run_rl_maneuver_waypoints_w135.sh
# monitor: tail -f rl_models_path1_maneuver_wp_w135/train.log

EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_w135.sh
```

## Prior: RL selects next-3 path checkpoints (gate skipping — superseded)

Earlier mis-interpretation: RL picked which path gates to aim at. Useful progress
signal, but not the intended tack/jibe waypoint planner.

## Prior: Global checkpoints → classical spline local → MPC

Hierarchy (classical first; RL local later):

```text
Global (fixed)     Local (classical)              Tracker
checkpoints 10–50m → 10-pt (x,y,yaw,vx,r) spline → LinearMPC
```

Default local plan is **baseline-like** (same polyline as FOLLOW zero-plan) so
behavior matches current waypoint MPC. Global gates remain for mission structure.

```bash
# 180 s match check vs zero-plan MPC (−45°, 25 m spacing)
bash scripts/run_spline_state_mpc_eval.sh
# longer: EP=720 SPACING=20 bash scripts/run_spline_state_mpc_eval.sh
```

Results: `research/path1_spline_state_mpc/` (MATCH YES on −45° / 180 s).

## Prior: Discrete tack/jibe → MPC

RL outputs a discrete mode every 5 s; linear MPC tracks the resulting local polyline
(schedule sail, `run_py_fidelity`):

| Mode | Reference |
|------|-----------|
| FOLLOW | zero-offset path waypoints |
| TACK_PORT / TACK_STBD | close-hauled ±45° off dead upwind |
| JIBE_PORT / JIBE_STBD | broad reach ±135° off dead upwind |

Train default: **−135°** (upwind pressure). FOLLOW-only is the ablation baseline.

```bash
bash scripts/run_discrete_maneuver_mpc_w135.sh
# monitor: tail -f rl_models_path1_discrete_maneuver_w135/train.log

EVAL_ONLY=1 bash scripts/run_discrete_maneuver_mpc_w135.sh
```

## Prior: Checkpoint-split RL planner → MPC

Path split into 6 gates; RL plans local offsets toward the current gate; MPC tracks.
On −45°, zero-plan beat RL (5/6 CPs / 93% vs 4/6 / 69%).

```bash
bash scripts/run_checkpoint_planner_mpc_w45.sh
# monitor: tail -f rl_models_path1_cp_planner_mpc_w45/train.log

# Segment plots (after train, or zero-plan only):
EVAL_ONLY=1 bash scripts/run_checkpoint_planner_mpc_w45.sh
```

## Prior: RL path planner → MPC tracker

High-level PPO outputs lateral waypoint offsets; low-level linear MPC tracks them
(schedule sail, `run_py_fidelity`).

```bash
bash scripts/run_rl_planner_mpc_w45.sh
# monitor: tail -f rl_models_path1_planner_mpc_w45/train.log
```

## Phase C: classical controllers + event-triggered SMC

Fair path-1 comparison via ``run.simulate`` (not gym), **schedule sail** (same as table MPC):

| Controller | Notes |
|------------|--------|
| Riccati | `heading_controller` (run.py non-MPC) |
| MRAC | `MRACHeadingController` |
| SMC | continuous `YawSMC` |
| ET-SMC | event-triggered SMC (`|s|>σ` or `t≥Tmax`) |

```bash
# Quick smoke (−45°, 120 s)
SMOKE=1 bash scripts/research_phase_c.sh

# Full paper durations (−45° 720 s, −135° 1400 s)
bash scripts/research_phase_c.sh
# monitor: tail -f research/path1_phase_c/eval.log
```

Results: `research/path1_phase_c/results.json`, plots in `plots/`.

## AI track: Neural predictive control (−45°)

Rudder-only policy, `sail_mode=apparent_wind`. Train with Euler + short-horizon
open-loop predictive cost (CT² / heading / progress); paper eval on dopri5.

```bash
bash scripts/run_npc_w45.sh
# monitor: tail -f rl_models_path1_npc_w45/train.log

# Optional warm-start from heading DAgger:
# LOAD_MODEL=rl_models_path1_dagger_w45_heading_aw/best/best_model.zip bash scripts/run_npc_w45.sh

# Paper-style eval (−45°)
PYTHONPATH=src venv/bin/python -u src/eval_mpc_aligned_rl.py \
  --model rl_models_path1_npc_w45/best/best_model.zip \
  --vecnorm rl_models_path1_npc_w45/vecnormalize.pkl --wind -45
```

## Prior: DAgger rudder-only → residual RL

Shared sail: `sail_mode=apparent_wind` (controllers learn **rudder only**).

```bash
# Ablation: -45° only + Riccati heading expert (sail-consistent)
bash scripts/run_dagger_w45_heading_aw.sh
# monitor: tail -f rl_models_path1_dagger_w45_heading_aw/train.log

# Earlier: DAgger with MPC rudder labels (sail mismatch; weak full-loop)
bash scripts/run_dagger_rudder_aw.sh

# After a DAgger run: paper eval + residual RL
DAGGER=rl_models_path1_dagger_w45_heading_aw bash scripts/run_after_dagger_residual.sh
```

## Phase B — RL → MPC (Q, R)  *(done; did not beat defaults)*

Meta-RL tunes linear MPC cost weights every 5 s; MPC solves on the nonlinear plant.

**Baseline alignment (Option A):** default weights must match `run.py` MPC (~11 m / ~6 m CTE RMS).

```bash
# Quick check (120 s)
PYTHONPATH=src venv/bin/python -u src/verify_mpc_weights_baseline.py --wind-deg -45 --episode-seconds 120

# Full paper duration
PYTHONPATH=src venv/bin/python -u src/verify_mpc_weights_baseline.py --wind-deg -45 --full
PYTHONPATH=src venv/bin/python -u src/verify_mpc_weights_baseline.py --wind-deg -135 --full
```

Uses `run_py_fidelity`: per-step MPC, forward waypoint buffer, predefined sail, cmd smoothing.

```bash
# Phase B train + eval (after baseline passes)
SMOKE=1 bash scripts/research_phase_b.sh
nohup bash scripts/research_phase_b.sh >> research/path1_mpc_weights_rl/train.log 2>&1 &
```

Layout: `research/path1_mpc_weights_rl/` — `best/best_model.zip`, `vecnormalize.pkl`, `eval_results.json`.

MPC baseline (path 1): −45° CTE RMS 11.1 m, −135° 6.3 m.

---

## Phase 0/1 — imitation (paused)

High-fidelity imitation baseline: MPC demonstrations on dopri5 physics, BC policy, full-loop eval.

## Layout

```
research/path1_phase0/
  mpc_demos.npz       # MPC (obs, action) transitions
  collect_meta.json   # per-wind MPC rollout stats
  best/best_model.zip # BC policy
  vecnormalize.pkl
  paper_eval_w45.json
  paper_eval_w135.json
  pipeline.log
```

## Run

```bash
# Full pipeline (collect may take many hours on -135°)
nohup bash scripts/research_phase0_pipeline.sh >> research/path1_phase0/pipeline.log 2>&1 &

# Or step by step:
PYTHONPATH=src venv/bin/python -u src/train_bc_from_mpc.py \
  --path-id 1 --match-run-py --mpc-aligned \
  --wind -45 --wind -135 --wind-seconds=-45:720,-135:1400 \
  --save-dir research/path1_phase0 --collect-only

PYTHONPATH=src venv/bin/python -u src/train_bc_from_mpc.py \
  --demos research/path1_phase0/mpc_demos.npz \
  --save-dir research/path1_phase0 --net-arch 256,256,256,256 --bc-epochs 30
```

## MPC reference (path 1, full loop)

| Wind | CTE RMS |
|------|---------|
| −45° | 11.1 m |
| −135° | 6.3 m |

Phase 2 (after BC ceiling measured): wind conditioning, residual, or upwind structure.
