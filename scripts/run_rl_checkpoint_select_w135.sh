#!/usr/bin/env bash
# RL selects next-3 global checkpoints → spline → MPC (path 1, default −135°).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_cp_select_w135}"
STEPS="${STEPS:-200000}"
WINDS="${WINDS:--135}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Checkpoint-select eval only ==="
  mkdir -p "$SAVE/cp_select_eval"
  "$PY" -u src/eval_rl_checkpoint_select.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --episode-seconds 1400
  exit 0
fi

echo "=== RL checkpoint-select → spline → MPC | winds=$WINDS ==="
nohup "$PY" -u src/train_rl_checkpoint_select.py \
  --path-id 1 \
  --wind-directions "$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 500 \
  --eval-episode-seconds 1400 \
  --spacing-m 25 \
  --candidate-window 8 \
  --n-select 3 \
  --n-local-points 10 \
  --curriculum-start-m 500 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After train: EVAL_ONLY=1 bash scripts/run_rl_checkpoint_select_w135.sh"
