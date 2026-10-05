#!/usr/bin/env bash
# Fast DAgger: ~hours instead of weeks (Euler rollouts, short episodes, label subsampling).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python

SAVE=rl_models_path1_dagger_deep_fair_fast
V2=rl_models_path1_dagger_deep_fair_v2

mkdir -p "$SAVE"
nohup "$PY" -u src/train_dagger_from_mpc.py \
  --path-id 1 --wind -45 --wind -135 \
  --rollout-wind-seconds=-45:360,-135:480 \
  --eval-wind-seconds=-45:360,-135:480 \
  --dagger-iters 3 --bc-epochs-per-iter 10 \
  --net-arch 512,512,512,512,512,512 \
  --curriculum-segment-m 400 \
  --label-every 2 \
  --fast-rollout-physics \
  --stop-at-segment-end \
  --load-model "$V2/best/best_model.zip" \
  --device cuda \
  --save-dir "$SAVE" \
  > "$SAVE/train.log" 2>&1 &
echo "Fast DAgger PID=$!  log=$SAVE/train.log"
