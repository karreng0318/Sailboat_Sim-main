#!/usr/bin/env bash
# Checkpoint-split RL planner → MPC (path 1, -45°).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_cp_planner_mpc_w45}"
STEPS="${STEPS:-200000}"
NCP="${N_CHECKPOINTS:-6}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Checkpoint eval only ==="
  "$PY" -u src/eval_checkpoint_planner_mpc.py \
    --save-dir "$SAVE" \
    --wind-deg -45 \
    --n-checkpoints "$NCP" \
    --episode-seconds 720
  exit 0
fi

echo "=== Checkpoint RL planner → MPC | -45° | n_cp=$NCP ==="
nohup "$PY" -u src/train_checkpoint_planner_mpc.py \
  --path-id 1 \
  --wind-directions -45 \
  --timesteps "$STEPS" \
  --n-checkpoints "$NCP" \
  --capture-m 30 \
  --episode-seconds 400 \
  --eval-episode-seconds 720 \
  --curriculum-start-m 500 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After train: EVAL_ONLY=1 bash scripts/run_checkpoint_planner_mpc_w45.sh"
