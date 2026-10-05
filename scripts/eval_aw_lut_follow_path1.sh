#!/usr/bin/env bash
# FOLLOW-only path-1 check of the AWA sheet LUT (no policy, no retrain).
# v2: 41/48° hysteresis only — do not sheet tighter than schedule cruise.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

OUT="${OUT:-rl_models_path1_maneuver_wp_aw_lut_follow_v2}"
mkdir -p "$OUT"
echo "=== FOLLOW path1 sail=aw_lut (41/48 hysteresis) → $OUT ==="
nohup "$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$OUT" \
  --skip-policy \
  --modes follow \
  --paths "${EVAL_PATHS:-1}" \
  --winds="${EVAL_WINDS:--135,-45,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --episode-seconds "${EPISODE_SECONDS:-1400}" \
  --no-plan-snapshots \
  --aw-lut-sail \
  --plot-dir "$OUT" \
  >> "$OUT/eval.log" 2>&1 &
echo "PID=$!  log=$OUT/eval.log"
