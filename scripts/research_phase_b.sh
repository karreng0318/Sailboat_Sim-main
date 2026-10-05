#!/usr/bin/env bash
# Phase B: RL learns MPC Q/R weights; linear MPC executes control on path 1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"

SAVE_DIR="${SAVE_DIR:-research/path1_mpc_weights_rl_v2}"
TIMESTEPS="${TIMESTEPS:-200000}"
EPISODE_SEC="${EPISODE_SEC:-180}"
SMOKE="${SMOKE:-0}"
SAIL_MODE="${SAIL_MODE:-apparent_wind}"

mkdir -p "$SAVE_DIR"

if [[ "$SMOKE" == "1" ]]; then
  echo "=== Phase B smoke (2k steps, Euler, sail=${SAIL_MODE}) ==="
  "$PY" -u src/train_mpc_weights_rl.py \
    --path-id 1 --match-run-py --fast-integrator --run-py-fidelity \
    --sail-mode "$SAIL_MODE" --no-predefined-sail \
    --timesteps 2000 --episode-seconds 60 --mpc-interval 1 \
    --n-envs 1 --save-dir "${SAVE_DIR}_smoke" \
    --wind-directions=-45,-135
  echo "=== Smoke eval (short -45 only) ==="
  "$PY" -u src/eval_mpc_weights_rl.py \
    --save-dir "${SAVE_DIR}_smoke" \
    --wind-deg -45 \
    --out-json "${SAVE_DIR}_smoke/smoke_eval.json" || true
  exit 0
fi

echo "=== Phase B train: PPO MPC weights (sail=${SAIL_MODE}) ==="
"$PY" -u src/train_mpc_weights_rl.py \
  --path-id 1 --match-run-py --fast-integrator --run-py-fidelity \
  --sail-mode "$SAIL_MODE" --no-predefined-sail \
  --timesteps "$TIMESTEPS" \
  --episode-seconds "$EPISODE_SEC" \
  --n-envs 2 \
  --save-dir "$SAVE_DIR" \
  --wind-directions=-45,-135 \
  --mpc-interval 1 \
  2>&1 | tee -a "${SAVE_DIR}/train.log"

echo "=== Phase B eval: paper winds full loop ==="
"$PY" -u src/eval_mpc_weights_rl.py \
  --save-dir "$SAVE_DIR" \
  --out-json "${SAVE_DIR}/eval_results.json"

echo "Done. Results: ${SAVE_DIR}/eval_results.json"
