#!/usr/bin/env bash
# Eval the saved BEST checkpoint (smooth_v7).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

BEST="${BEST:-rl_models_path1_maneuver_wp_BEST}"
if [[ ! -e "$BEST/best/best_model.zip" ]]; then
  echo "Creating BEST -> rl_models_path1_maneuver_wp_smooth_v7"
  rm -f "$BEST"
  ln -sfn rl_models_path1_maneuver_wp_smooth_v7 "$BEST"
fi

echo "=== BEST eval ($BEST) ==="
"$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$BEST" \
  --winds=-135,-45,0,45 \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --episode-seconds 1400
