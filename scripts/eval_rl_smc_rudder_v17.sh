#!/usr/bin/env bash
# Zero-shot: v17 policy + FOLLOW ablation with base YawSMC rudder (not LinearMPC).
# Sail stays AWA LUT. Same paths/winds as the official v17 eval.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_lookahead_v17}"
OUT="${OUT:-$SAVE/maneuver_wp_eval_smc}"
mkdir -p "$OUT"

echo "=== v17 + base YawSMC rudder → $OUT ==="
nohup "$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$SAVE" \
  --model-path "$SAVE/best/best_model.zip" \
  --vecnorm-path "$SAVE/vecnormalize.pkl" \
  --paths "${EVAL_PATHS:-1,2}" \
  --winds="${EVAL_WINDS:--135,-45,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --ds-max-m 50 \
  --max-target-range-m 100 \
  --lookahead-m 80,150 \
  --episode-seconds 1400 \
  --no-plan-snapshots \
  --aw-lut-sail \
  --rudder-law smc \
  --plot-dir "$OUT" \
  >> "$OUT/eval.log" 2>&1 &
echo "PID=$!  log=$OUT/eval.log"
