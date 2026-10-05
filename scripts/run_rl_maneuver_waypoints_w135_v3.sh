#!/usr/bin/env bash
# v3: next-2 free waypoints only (4-D action). Fresh train — no warm-start from 5-WP policy.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_w135_v3}"
STEPS="${STEPS:-150000}"
NWP="${NWP:-2}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Maneuver-waypoint v3 eval (n_wp=$NWP) ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --n-waypoints "$NWP" \
    --max-lat-m 50 \
    --episode-seconds 1400
  exit 0
fi

echo "=== RL maneuver waypoints v3 (next $NWP points, fresh) → $SAVE ==="
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --wind-directions -135 \
  --timesteps "$STEPS" \
  --episode-seconds 700 \
  --eval-episode-seconds 1400 \
  --n-waypoints "$NWP" \
  --n-local-points 10 \
  --max-lat-m 50 \
  --ent-coef 0.02 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_w135_v3.sh"
