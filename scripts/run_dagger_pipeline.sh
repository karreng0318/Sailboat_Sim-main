#!/usr/bin/env bash
# DAgger pipeline: long durations, then deep-net fallback, then RL fine-tune.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=
export PYTHONUNBUFFERED=1
PY=venv/bin/python

SHORT=rl_models_path1_dagger
LONG=rl_models_path1_dagger_long
DEEP=rl_models_path1_dagger_deep
FT=rl_models_path1_dagger_ft

pass_criteria() {
  local log="$1"
  python3 - <<PY
import json, sys
from pathlib import Path
p = Path("$log")
if not p.exists():
    sys.exit(1)
lines = [json.loads(l) for l in p.read_text().strip().split("\n") if l.strip()]
if not lines:
    sys.exit(1)
last = lines[-1]["eval"]
ok45 = last.get("-45", {}).get("mean_ct", 999) < 12 and last["-45"]["lap_progress"] > 0.25
ok135 = last.get("-135", {}).get("mean_ct", 999) < 12 and last["-135"]["lap_progress"] > 0.05
print("  -45°: prog=%.1f%% CT=%.1fm  pass=%s" % (
    100*last["-45"]["lap_progress"], last["-45"]["mean_ct"], ok45))
print("  -135°: prog=%.1f%% CT=%.1fm  pass=%s" % (
    100*last["-135"]["lap_progress"], last["-135"]["mean_ct"], ok135))
sys.exit(0 if (ok45 and ok135) else 1)
PY
}

echo "=== Phase 1: long DAgger (-45:720s, -135:1400s) ==="
mkdir -p "$LONG"
$PY -u src/train_dagger_from_mpc.py \
  --path-id 1 --wind -45 --wind -135 \
  --wind-seconds=-45:720,-135:1400 \
  --dagger-iters 5 --bc-epochs-per-iter 20 \
  --curriculum-segment-m 400 \
  --load-model "$SHORT/best/best_model.zip" \
  --save-dir "$LONG" \
  2>&1 | tee -a "$LONG/train.log"

if pass_criteria "$LONG/dagger_log.jsonl"; then
  echo "Long DAgger PASSED criteria."
  BEST="$LONG"
else
  echo "=== Phase 2: deep net DAgger (512x6, long durations, fresh) ==="
  mkdir -p "$DEEP"
  $PY -u src/train_dagger_from_mpc.py \
    --path-id 1 --wind -45 --wind -135 \
    --wind-seconds=-45:720,-135:1400 \
    --dagger-iters 5 --bc-epochs-per-iter 25 \
    --net-arch 512,512,512,512,512,512 \
    --curriculum-segment-m 400 \
    --save-dir "$DEEP" \
    2>&1 | tee -a "$DEEP/train.log"
  if pass_criteria "$DEEP/dagger_log.jsonl"; then
    BEST="$DEEP"
  else
    BEST="$LONG"
    echo "Deep net did not pass; continuing RL fine-tune from long run checkpoint."
  fi
fi

echo "=== Phase 3: RL fine-tune (MPC-aligned, match_run_py) ==="
mkdir -p "$FT"
$PY src/train_mpc_aligned_rl.py \
  --path-id 1 --match-run-py \
  --load-model "$BEST/best/best_model.zip" \
  --vecnorm "$BEST/vecnormalize.pkl" \
  --timesteps 300000 --n-envs 2 \
  --net-arch 256,256,256,256,256,256 \
  --save-dir "$FT" \
  2>&1 | tee -a "$FT/train.log"

echo "Pipeline complete. Best dagger: $BEST  RL fine-tune: $FT"
