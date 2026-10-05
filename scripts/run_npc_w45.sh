#!/usr/bin/env bash
# Neural predictive control: rudder-only, apparent-wind sail, -45° first.
# Train: Euler + short-horizon predictive cost. Eval: use eval_mpc_aligned_rl.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_npc_w45}"
STEPS="${STEPS:-300000}"
mkdir -p "$SAVE"

WARMSTART_ARGS=()
if [[ -n "${LOAD_MODEL:-}" ]]; then
  WARMSTART_ARGS+=(--load-model "$LOAD_MODEL" --reset-timesteps)
  if [[ -n "${VECNORM:-}" ]]; then
    WARMSTART_ARGS+=(--vecnorm "$VECNORM")
  fi
fi

echo "=== NPC -45° | sail=apparent_wind | predictive horizon ==="
nohup "$PY" -u src/train_npc.py \
  --path-id 1 \
  --wind-directions -45 \
  --timesteps "$STEPS" \
  --episode-seconds 300 \
  --eval-episode-seconds 480 \
  --n-envs 2 \
  --curriculum-start-m 400 \
  --pred-horizon 25 \
  --pred-weight 0.05 \
  --net-arch 256,256,256,256 \
  --save-dir "$SAVE" \
  "${WARMSTART_ARGS[@]}" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After train:"
echo "  PYTHONPATH=src venv/bin/python -u src/eval_mpc_aligned_rl.py \\"
echo "    --model $SAVE/best/best_model.zip --vecnorm $SAVE/vecnormalize.pkl --wind -45"
