#!/usr/bin/env bash
# Path 7 S-curve: FOLLOW (on-path LinearMPC) vs v17 RL.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_lookahead_v17}"
OUT="${OUT:-$SAVE/maneuver_wp_eval_s_curve}"
mkdir -p "$OUT"

echo "=== path 7 S-curve FOLLOW vs policy → $OUT ==="
"$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$SAVE" \
  --paths 7 \
  --winds="${EVAL_WINDS:--135,-45,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --ds-max-m 50 \
  --max-target-range-m 100 \
  --lookahead-m 80,150 \
  --episode-seconds "${EP_S:-800}" \
  --aw-lut-sail \
  --plot-dir "$OUT"
echo "wrote $OUT/summary.txt"
