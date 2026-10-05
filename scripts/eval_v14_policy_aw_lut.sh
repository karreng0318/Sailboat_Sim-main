#!/usr/bin/env bash
# Re-eval last good schedule policy (v14 best) with 41/48° AWA LUT sail.
# Does not overwrite the schedule plots in maneuver_wp_eval/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_path5_v14}"
OUT="${OUT:-$SAVE/maneuver_wp_eval_aw_lut}"
mkdir -p "$OUT"

echo "=== v14 policy + aw_lut → $OUT ==="
nohup "$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$SAVE" \
  --model-path "$SAVE/best/best_model.zip" \
  --vecnorm-path "$SAVE/vecnormalize.pkl" \
  --paths "${EVAL_PATHS:-1,2}" \
  --winds="${EVAL_WINDS:--135,-45,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --episode-seconds 1400 \
  --no-plan-snapshots \
  --aw-lut-sail \
  --plot-dir "$OUT" \
  >> "$OUT/eval.log" 2>&1 &
echo "PID=$!  log=$OUT/eval.log"
