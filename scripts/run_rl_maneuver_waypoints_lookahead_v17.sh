#!/usr/bin/env bash
# v17: look ahead 80/150 m at path heading vs wind, unlock RL before irons.
# Longer Δs / MPC range so a tack corridor can start ~30–50 s early.
# Warm-start v14 best (path-1 −135 87%), not v16 (24%). Same obs/action dim.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_lookahead_v17}"
WARM="${WARM:-rl_models_path1_maneuver_wp_path5_v14}"
STEPS="${STEPS:-200000}"
NWP="${NWP:-2}"
WINDS="${WINDS:--135,-45,0,45}"
PATHS="${PATHS:-1,2}"
DS_MAX="${DS_MAX:-50}"
RANGE="${RANGE:-100}"
LOOKAHEAD="${LOOKAHEAD:-80,150}"
mkdir -p "$SAVE"

eval_model_dir="$SAVE"
if [[ ! -f "$SAVE/best/best_model.zip" && -f "$WARM/best/best_model.zip" ]]; then
  eval_model_dir="$WARM"
fi

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== lookahead v17 eval (model=$eval_model_dir) ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$eval_model_dir" \
    --paths "${EVAL_PATHS:-1,2}" \
    --winds="${EVAL_WINDS:--135,-45,0,45}" \
    --n-waypoints "$NWP" \
    --max-lat-m 25 \
    --ds-max-m "$DS_MAX" \
    --max-target-range-m "$RANGE" \
    --lookahead-m "$LOOKAHEAD" \
    --episode-seconds 1400 \
    --no-plan-snapshots \
    --aw-lut-sail \
    --plot-dir "$SAVE/maneuver_wp_eval"
  exit 0
fi

LOAD_MODEL=""
LOAD_VN=""
if [[ -f "$WARM/best/best_model.zip" ]]; then
  LOAD_MODEL="--load-model $WARM/best/best_model.zip"
  if [[ -f "$WARM/vecnormalize.pkl" ]]; then
    LOAD_VN="--load-vecnorm $WARM/vecnormalize.pkl"
  fi
  echo "warm-start from $WARM (reset timesteps, sail=aw_lut, lookahead=$LOOKAHEAD)"
fi

echo "=== RL maneuver v17 lookahead → $SAVE  paths=$PATHS winds=$WINDS ds_max=$DS_MAX range=$RANGE ==="
# shellcheck disable=SC2086
nohup "$PY" -u src/train_rl_maneuver_waypoints.py \
  --path-id 1 \
  --paths "$PATHS" \
  --eval-path-id 1 \
  --wind-directions="$WINDS" \
  --timesteps "$STEPS" \
  --episode-seconds 700 \
  --eval-episode-seconds 1400 \
  --n-waypoints "$NWP" \
  --n-local-points 10 \
  --max-lat-m 25 \
  --ds-max-m "$DS_MAX" \
  --max-target-range-m "$RANGE" \
  --lookahead-m "$LOOKAHEAD" \
  --ent-coef 0.02 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --aw-lut-sail \
  --reset-timesteps \
  --save-dir "$SAVE" \
  $LOAD_MODEL \
  $LOAD_VN \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_lookahead_v17.sh"
