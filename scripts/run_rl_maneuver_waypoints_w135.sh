#!/usr/bin/env bash
# RL free waypoints for follow/tack/jibe → spline → MPC (path 1, −135°).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_w135}"
STEPS="${STEPS:-200000}"
WINDS="${WINDS:--135}"
NWP="${N_WAYPOINTS:-5}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Maneuver-waypoint eval only ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --n-waypoints "$NWP" \
    --episode-seconds 1400
  exit 0
fi

echo "=== RL maneuver waypoints → spline → MPC | winds=$WINDS n_wp=$NWP ==="
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --wind-directions "$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 500 \
  --eval-episode-seconds 1400 \
  --n-waypoints "$NWP" \
  --n-local-points 10 \
  --max-lat-m 80 \
  --curriculum-start-m 500 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After train: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_w135.sh"
