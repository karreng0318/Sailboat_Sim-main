#!/usr/bin/env bash
# v7: fresh train with path yaw-rate limit + dlat clamp + follow gate.
# Compare against rl_models_path1_maneuver_wp_BASELINE (multi_v5).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_smooth_v7}"
STEPS="${STEPS:-200000}"
NWP="${NWP:-2}"
WINDS="${WINDS:--135,-45,-90}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== smooth v7 eval (vs BASELINE) ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --winds=-135,-45,0,45 \
    --n-waypoints "$NWP" \
    --max-lat-m 25 \
    --max-target-range-m 55 \
    --episode-seconds 1400
  echo "Baseline plots: rl_models_path1_maneuver_wp_BASELINE/maneuver_wp_eval/"
  exit 0
fi

echo "=== RL maneuver smooth v7 (fresh, yaw-rate+dlat limits) → $SAVE ==="
echo "Baseline to beat: rl_models_path1_maneuver_wp_BASELINE (multi_v5)"
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --wind-directions="$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 700 \
  --eval-episode-seconds 1400 \
  --n-waypoints "$NWP" \
  --n-local-points 10 \
  --max-lat-m 25 \
  --max-target-range-m 55 \
  --ent-coef 0.02 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_smooth_v7.sh"
