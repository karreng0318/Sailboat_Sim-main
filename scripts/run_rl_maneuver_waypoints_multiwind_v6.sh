#!/usr/bin/env bash
# v6: fine-tune multi_v5 with upwind gate + stronger follow prior (fix -45 reach).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

PREV="${PREV:-rl_models_path1_maneuver_wp_multi_v5}"
SAVE="${SAVE:-rl_models_path1_maneuver_wp_multi_v6}"
STEPS="${STEPS:-120000}"
NWP="${NWP:-2}"
# Emphasize -45 (reach) while keeping upwind pressure.
WINDS="${WINDS:--45,-135,-90}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Maneuver-waypoint multi-wind v6 eval ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --n-waypoints "$NWP" \
    --max-lat-m 25 \
    --max-target-range-m 55 \
    --episode-seconds 1400
  exit 0
fi

echo "=== RL maneuver waypoints v6 (gate+follow prior, winds=$WINDS) → $SAVE ==="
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
  --ent-coef 0.015 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --schedule-sail \
  --load-model "$PREV/best/best_model.zip" \
  --load-vecnorm "$PREV/vecnormalize.pkl" \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_multiwind_v6.sh"
