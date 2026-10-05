#!/usr/bin/env bash
# 5 scripted movers on path 1 (one figure-8). FOLLOW vs v17 — no OA in the policy.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_lookahead_v17}"
OUT="${OUT:-$SAVE/maneuver_wp_eval_moving_obs}"
mkdir -p "$OUT"

echo "=== moving obstacles (figure-8 + 4) → $OUT ==="
"$PY" -u src/eval_rl_moving_obstacles.py \
  --save-dir "$SAVE" \
  --paths "${EVAL_PATHS:-1}" \
  --winds="${EVAL_WINDS:--135,-45}" \
  --obstacle-radius-m "${OBS_R:-14}" \
  --episode-seconds "${EP_S:-800}" \
  --ds-max-m 50 \
  --max-target-range-m 100 \
  --lookahead-m 80,150 \
  --plot-dir "$OUT"
echo "wrote $OUT/summary.txt"
