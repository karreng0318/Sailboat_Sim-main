#!/usr/bin/env bash
# Path 1 only: v17 policy vs FOLLOW, inner rudder = lookahead YawSMC.
# Same SMC sample as run.py: LOS to γ(s* + max(20, V T)), T=10 s.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_lookahead_v17}"
OUT="${OUT:-$SAVE/maneuver_wp_eval_rl_smc_path1}"
mkdir -p "$OUT"

echo "=== RL + SMC path 1 → $OUT ==="
nohup "$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir "$SAVE" \
  --model-path "$SAVE/best/best_model.zip" \
  --vecnorm-path "$SAVE/vecnormalize.pkl" \
  --paths 1 \
  --winds="${EVAL_WINDS:--45,-135,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --ds-max-m 50 \
  --max-target-range-m 100 \
  --lookahead-m 80,150 \
  --episode-seconds 1400 \
  --modes follow,policy \
  --no-plan-snapshots \
  --aw-lut-sail \
  --rudder-law smc \
  --smc-lambda "${SMC_LAMBDA:-0.3}" \
  --smc-k "${SMC_K:-0.20}" \
  --smc-phi "${SMC_PHI:-0.30}" \
  --smc-lookahead-s "${SMC_LOOKAHEAD_S:-10}" \
  --plot-dir "$OUT" \
  >> "$OUT/eval.log" 2>&1 &
echo "PID=$!  log=$OUT/eval.log"
