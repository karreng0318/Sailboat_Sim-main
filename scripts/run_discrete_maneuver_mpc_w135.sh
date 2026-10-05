#!/usr/bin/env bash
# Discrete tack/jibe RL → MPC (path 1, default −135°).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_discrete_maneuver_w135}"
STEPS="${STEPS:-200000}"
WINDS="${WINDS:--135}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== Discrete maneuver eval only ==="
  mkdir -p "$SAVE/maneuver_eval"
  "$PY" -u src/eval_discrete_maneuver_mpc.py \
    --save-dir "$SAVE" \
    --winds=-135,-45 \
    --episode-seconds 1400
  exit 0
fi

echo "=== Discrete tack/jibe → MPC | winds=$WINDS ==="
nohup "$PY" -u src/train_discrete_maneuver_mpc.py \
  --path-id 1 \
  --wind-directions "$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 500 \
  --eval-episode-seconds 1400 \
  --curriculum-start-m 500 \
  --n-envs 2 \
  --schedule-sail \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After train: EVAL_ONLY=1 bash scripts/run_discrete_maneuver_mpc_w135.sh"
