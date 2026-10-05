#!/usr/bin/env bash
# Zero-shot BEST policy across generate_global_traj presets × wind angles.
# Same hierarchical setup (2 WP → spline → LinearMPC); FOLLOW = pure on-path MPC.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

BEST="${BEST:-rl_models_path1_maneuver_wp_BEST}"
OUT="${OUT:-${BEST}/maneuver_wp_multipath}"
PATHS="${PATHS:-1,2}"
WINDS="${WINDS:--135,-45,0,45}"

mkdir -p "$OUT"
echo "=== multipath eval → $OUT ==="
echo "paths=$PATHS  winds=$WINDS  model=$BEST"

"$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$BEST" \
  --paths "$PATHS" \
  --winds="$WINDS" \
  --modes follow,policy \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --episode-seconds 1400 \
  --no-plan-snapshots \
  --plot-dir "$OUT" \
  2>&1 | tee "$OUT/eval.log"

echo "done → $OUT/summary.txt"
