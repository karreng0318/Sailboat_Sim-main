#!/usr/bin/env bash
# Phase C: classical controllers + event-triggered SMC on path 1 (paper winds).
# Uses run.simulate + schedule sail (same plant as table MPC).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-research/path1_phase_c}"
SAIL="${SAIL_MODE:-schedule}"
mkdir -p "$SAVE"

if [[ "${SMOKE:-0}" == "1" ]]; then
  echo "=== Phase C SMOKE (−45°, 120 s, sail=$SAIL) ==="
  "$PY" -u src/eval_classical_controllers.py \
    --path-id 1 \
    --wind-deg -45 \
    --episode-seconds 120 \
    --sail-mode "$SAIL" \
    --controllers riccati,mrac,smc,et_smc \
    --et-sigma 0.2 --et-tmax 1.0 \
    --save-dir "$SAVE/smoke"
  exit 0
fi

echo "=== Phase C paper eval (sail=$SAIL) ==="
nohup "$PY" -u src/eval_classical_controllers.py \
  --path-id 1 \
  --sail-mode "$SAIL" \
  --controllers riccati,mrac,smc,et_smc \
  --et-sigma 0.2 --et-tmax 1.0 \
  --save-dir "$SAVE" \
  >> "$SAVE/eval.log" 2>&1 &
echo "PID=$!  log=$SAVE/eval.log"
echo "Plots/JSON -> $SAVE/"
