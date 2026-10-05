#!/usr/bin/env bash
# Eval / point at the frozen working baseline (multi_v5).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

BASE="${BASE:-rl_models_path1_maneuver_wp_BASELINE}"
# Symlink or copy target
if [[ ! -e "$BASE/best/best_model.zip" ]]; then
  echo "Baseline link missing; creating -> rl_models_path1_maneuver_wp_multi_v5"
  rm -f "$BASE"
  ln -sfn rl_models_path1_maneuver_wp_multi_v5 "$BASE"
fi

echo "=== Baseline eval ($BASE) ==="
mkdir -p "$BASE/maneuver_wp_eval"
"$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$BASE" \
  --winds=-135,-45,0,45 \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --episode-seconds 1400
