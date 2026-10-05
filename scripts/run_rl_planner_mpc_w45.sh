#!/usr/bin/env bash
# RL path planner (high level) + linear MPC tracker (low level), path 1, -45°.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_planner_mpc_w45}"
STEPS="${STEPS:-200000}"
mkdir -p "$SAVE"

echo "=== RL planner → MPC | -45° | schedule sail ==="
nohup "$PY" -u src/train_rl_planner_mpc.py \
  --path-id 1 \
  --wind-directions -45 \
  --timesteps "$STEPS" \
  --episode-seconds 300 \
  --eval-episode-seconds 480 \
  --n-envs 2 \
  --curriculum-start-m 400 \
  --plan-period 5 \
  --n-waypoints 4 \
  --waypoint-spacing 20 \
  --max-lat-m 40 \
  --schedule-sail \
  --net-arch 256,256,256 \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
