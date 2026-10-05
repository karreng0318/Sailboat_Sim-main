#!/usr/bin/env bash
# v2: continue from best maneuver-waypoint policy with corridor dwell + upwind shaping.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

PREV="${PREV:-rl_models_path1_maneuver_wp_w135}"
SAVE="${SAVE:-rl_models_path1_maneuver_wp_w135_v2}"
STEPS="${STEPS:-150000}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Maneuver-waypoint v2 eval only ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --n-waypoints 5 \
    --episode-seconds 1400
  exit 0
fi

echo "=== RL maneuver waypoints v2 (warm-start best) → $SAVE ==="
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --wind-directions -135 \
  --timesteps "$STEPS" \
  --episode-seconds 700 \
  --eval-episode-seconds 1400 \
  --n-waypoints 5 \
  --n-local-points 10 \
  --max-lat-m 80 \
  --ent-coef 0.01 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --schedule-sail \
  --load-model "$PREV/best/best_model.zip" \
  --load-vecnorm "$PREV/vecnormalize.pkl" \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_w135_v2.sh"
