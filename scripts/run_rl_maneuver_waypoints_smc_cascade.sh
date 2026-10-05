#!/usr/bin/env bash
# Continuous RL (MPC-style Δs,lat waypoints) + 2nd-order cascade YawSMC tracker.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_smc_cascade}"
STEPS="${STEPS:-200000}"
WINDS="${WINDS:--135,-45,0,45}"
PATHS="${PATHS:-1,13}"
EVAL_PATHS="${EVAL_PATHS:-1,13}"
LOOKAHEAD="${LOOKAHEAD:-80,150}"
SMC_LAMBDA="${SMC_LAMBDA:-0.3}"
SMC_LAMBDA_Y="${SMC_LAMBDA_Y:-0.015}"
SMC_K="${SMC_K:-0.20}"
SMC_PHI="${SMC_PHI:-0.30}"
SMC_FF="${SMC_FF:-1.0}"
SMC_LOOKAHEAD_M="${SMC_LOOKAHEAD_M:-100}"
N_WP="${N_WP:-2}"
MAX_LAT_M="${MAX_LAT_M:-25}"
mkdir -p "$SAVE"

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== cascade SMC + waypoint RL eval (model=$SAVE) ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$SAVE" \
    --paths "${EVAL_PATHS}" \
    --winds="${EVAL_WINDS:--135,-45,0,45}" \
    --n-waypoints "$N_WP" \
    --max-lat-m "$MAX_LAT_M" \
    --max-target-range-m 55 \
    --lookahead-m "$LOOKAHEAD" \
    --episode-seconds 1400 \
    --no-plan-snapshots \
    --aw-lut-sail \
    --rudder-law smc \
    --smc-cascade \
    --smc-lambda "$SMC_LAMBDA" \
    --smc-lambda-y "$SMC_LAMBDA_Y" \
    --smc-k "$SMC_K" \
    --smc-phi "$SMC_PHI" \
    --smc-ff-gain "$SMC_FF" \
    --smc-lookahead-m "$SMC_LOOKAHEAD_M" \
    --smc-action-mode waypoints \
    --plot-dir "$SAVE/maneuver_wp_eval"
  exit 0
fi

echo "=== RL waypoints + cascade SMC paths=$PATHS → $SAVE  winds=$WINDS ==="
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --paths "$PATHS" \
  --eval-path-id 1 \
  --wind-directions="$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 700 \
  --eval-episode-seconds 1400 \
  --n-waypoints "$N_WP" \
  --n-local-points 10 \
  --max-lat-m "$MAX_LAT_M" \
  --ds-max-m 35 \
  --max-target-range-m 55 \
  --lookahead-m "$LOOKAHEAD" \
  --ent-coef 0.02 \
  --curriculum-start-m 400 \
  --n-envs 2 \
  --aw-lut-sail \
  --rudder-law smc \
  --smc-cascade \
  --smc-lambda "$SMC_LAMBDA" \
  --smc-lambda-y "$SMC_LAMBDA_Y" \
  --smc-k "$SMC_K" \
  --smc-phi "$SMC_PHI" \
  --smc-ff-gain "$SMC_FF" \
  --smc-lookahead-m "$SMC_LOOKAHEAD_M" \
  --smc-action-mode waypoints \
  --reset-timesteps \
  --save-dir "$SAVE" \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_smc_cascade.sh"
