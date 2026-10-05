#!/usr/bin/env bash
# Step 2: DAgger rudder-only with shared apparent-wind sail (then residual RL).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_dagger_rudder_aw}"
mkdir -p "$SAVE"

echo "=== DAgger rudder-only (sail=apparent_wind) ==="
nohup "$PY" -u src/train_dagger_from_mpc.py \
  --path-id 1 \
  --sail-mode apparent_wind \
  --wind -45 --wind -135 \
  --rollout-wind-seconds=-45:360,-135:480 \
  --eval-wind-seconds=-45:360,-135:480 \
  --dagger-iters 4 \
  --bc-epochs-per-iter 12 \
  --net-arch 256,256,256,256 \
  --curriculum-segment-m 400 \
  --label-every 2 \
  --fast-rollout-physics \
  --stop-at-segment-end \
  --device cpu \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "DAgger PID=$!  log=$SAVE/train.log"
echo "When done: bash scripts/run_after_dagger_residual.sh"
