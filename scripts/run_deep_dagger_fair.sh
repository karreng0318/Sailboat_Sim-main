#!/usr/bin/env bash
# Deep DAgger (512x6) with conditions matched to dagger_long:
#   - BC warm-start on long's dataset (analogous to loading short checkpoint)
#   - 20 BC epochs/iter (not 25)
#   - policy executes from iter 1 (no MPC-only bootstrap)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=
export PYTHONUNBUFFERED=1
PY=venv/bin/python

SAVE=rl_models_path1_dagger_deep_fair
LONG_DATA=rl_models_path1_dagger_long/dagger_dataset.npz

mkdir -p "$SAVE"
$PY -u src/train_dagger_from_mpc.py \
  --path-id 1 --wind -45 --wind -135 \
  --wind-seconds=-45:720,-135:1400 \
  --dagger-iters 5 --bc-epochs-per-iter 20 \
  --net-arch 512,512,512,512,512,512 \
  --curriculum-segment-m 400 \
  --pretrain-dataset "$LONG_DATA" \
  --pretrain-epochs 8 \
  --save-dir "$SAVE" \
  2>&1 | tee -a "$SAVE/train.log"
