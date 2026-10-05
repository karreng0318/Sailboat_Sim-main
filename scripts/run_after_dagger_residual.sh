#!/usr/bin/env bash
# After DAgger rudder-only: paper eval, then MPC+residual RL (step 1).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

DAGGER="${DAGGER:-rl_models_path1_dagger_rudder_aw}"
RESIDUAL="${RESIDUAL:-rl_models_path1_mpc_residual_aw}"

echo "=== Paper eval: DAgger best ==="
"$PY" -u src/eval_mpc_aligned_rl.py \
  --save-dir "$DAGGER" \
  --sail-mode apparent_wind \
  --out-json "$DAGGER/paper_eval.json" || true

echo "=== Residual RL on MPC (rudder residual, apparent-wind sail) ==="
mkdir -p "$RESIDUAL"
nohup "$PY" -u src/train_mpc_residual_rl.py \
  --path-id 1 --match-run-py \
  --sail-mode apparent_wind \
  --timesteps 200000 \
  --episode-seconds 180 \
  --n-envs 2 \
  --curriculum --curriculum-start-m 400 \
  --wind-directions=-45,-135 \
  --residual-rudder-rad 0.35 \
  --device cpu \
  --save-dir "$RESIDUAL" \
  >> "$RESIDUAL/train.log" 2>&1 &
echo "Residual PID=$!  log=$RESIDUAL/train.log"
