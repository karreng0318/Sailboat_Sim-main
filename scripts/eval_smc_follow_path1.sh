#!/usr/bin/env bash
# FOLLOW-only base YawSMC on path 1 (no RL laterals).
# Gentle FOLLOW tune: λ=0.3, k=0.20, φ=0.30, LOS L=120 m, 12°/s heading slew.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

OUT="${OUT:-rl_models_path1_maneuver_wp_lookahead_v17/smc_follow_path1}"
mkdir -p "$OUT"

echo "=== FOLLOW + YawSMC path 1 → $OUT ==="
nohup "$PY" -u src/eval_rl_maneuver_waypoints.py \
  --save-dir rl_models_path1_maneuver_wp_lookahead_v17 \
  --paths 1 \
  --winds="${EVAL_WINDS:--45,-135,0,45}" \
  --n-waypoints 2 \
  --max-lat-m 25 \
  --ds-max-m 50 \
  --max-target-range-m 100 \
  --lookahead-m 80,150 \
  --episode-seconds 1400 \
  --modes follow \
  --skip-policy \
  --no-plan-snapshots \
  --aw-lut-sail \
  --rudder-law smc \
  --smc-lambda "${SMC_LAMBDA:-0.3}" \
  --smc-k "${SMC_K:-0.20}" \
  --smc-phi "${SMC_PHI:-0.30}" \
  --plot-dir "$OUT" \
  >> "$OUT/eval.log" 2>&1 &
echo "PID=$!  log=$OUT/eval.log"
