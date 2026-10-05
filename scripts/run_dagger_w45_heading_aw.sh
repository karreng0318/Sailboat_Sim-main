#!/usr/bin/env bash
# Ablation: DAgger on -45° only, apparent-wind sail + Riccati heading expert
# (expert/plant sail are consistent; no multi-wind conflict).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_dagger_w45_heading_aw}"
mkdir -p "$SAVE"

echo "=== DAgger -45° only | sail=apparent_wind | expert=heading ==="
nohup "$PY" -u src/train_dagger_from_mpc.py \
  --path-id 1 \
  --sail-mode apparent_wind \
  --expert heading \
  --wind -45 \
  --rollout-wind-seconds=-45:480 \
  --eval-wind-seconds=-45:480 \
  --dagger-iters 4 \
  --bc-epochs-per-iter 15 \
  --net-arch 256,256,256,256 \
  --curriculum-segment-m 800 \
  --label-every 1 \
  --fast-rollout-physics \
  --stop-at-segment-end \
  --device cpu \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "Collect: Euler + heading expert; eval: dopri5 segment."
