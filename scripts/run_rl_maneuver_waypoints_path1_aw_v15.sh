#!/usr/bin/env bash
# v15: path-1 only, apparent-wind sail (run.py sail_angle mapping).
# Path-1 apparent-wind sail. Warm-start v12, reset timesteps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

SAVE="${SAVE:-rl_models_path1_maneuver_wp_path1_aw_v15}"
WARM="${WARM:-rl_models_path1_maneuver_wp_multipath_v12}"
STEPS="${STEPS:-200000}"
NWP="${NWP:-2}"
WINDS="${WINDS:--135,-45,0,45}"
PATHS="${PATHS:-1}"
mkdir -p "$SAVE"

eval_model_dir="$SAVE"
if [[ ! -f "$SAVE/best/best_model.zip" && -f "$WARM/best/best_model.zip" ]]; then
  eval_model_dir="$WARM"
fi

if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
  echo "=== path1 AW v15 eval (model=$eval_model_dir sail=apparent_wind) ==="
  mkdir -p "$SAVE/maneuver_wp_eval"
  "$PY" -u src/eval_rl_maneuver_waypoints.py \
    --save-dir "$eval_model_dir" \
    --paths "${EVAL_PATHS:-1}" \
    --winds="${EVAL_WINDS:--135,-45,0,45}" \
    --n-waypoints "$NWP" \
    --max-lat-m 25 \
    --max-target-range-m 55 \
    --episode-seconds 1400 \
    --no-plan-snapshots \
    --apparent-wind-sail \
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
  echo "warm-start from $WARM (reset timesteps)"
fi

echo "=== RL maneuver v15 path1 AW → $SAVE  paths=$PATHS winds=$WINDS ==="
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
  --max-target-range-m 55 \
  --ent-coef 0.02 \
  --curriculum-start-m 600 \
  --n-envs 2 \
  --apparent-wind-sail \
  --reset-timesteps \
  --save-dir "$SAVE" \
  $LOAD_MODEL \
  $LOAD_VN \
  >> "$SAVE/train.log" 2>&1 &
echo "PID=$!  log=$SAVE/train.log"
echo "After: EVAL_ONLY=1 bash scripts/run_rl_maneuver_waypoints_path1_aw_v15.sh"
