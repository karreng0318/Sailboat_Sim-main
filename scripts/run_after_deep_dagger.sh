#!/usr/bin/env bash
# Wait for deep DAgger (512x6), then launch MPC + residual NN training.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=
export PYTHONUNBUFFERED=1
PY=venv/bin/python

DEEP=rl_models_path1_dagger_deep
LONG=rl_models_path1_dagger_long
RESID=rl_models_path1_mpc_residual
DEEP_LOG="$DEEP/train.log"

pass_criteria() {
  local log="$1"
  "$PY" - <<PY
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
print("  -45: prog=%.0f%% CT=%.1fm pass=%s" % (
    100*last["-45"]["lap_progress"], last["-45"]["mean_ct"], ok45))
print("  -135: prog=%.0f%% CT=%.1fm pass=%s" % (
    100*last["-135"]["lap_progress"], last["-135"]["mean_ct"], ok135))
sys.exit(0 if (ok45 and ok135) else 1)
PY
}

echo "=== Waiting for deep DAgger to finish ($DEEP) ==="
while true; do
  if [[ -f "$DEEP_LOG" ]] && grep -q "Done. Model" "$DEEP_LOG"; then
    echo "Deep DAgger complete."
    break
  fi
  if [[ -f "$DEEP_LOG" ]]; then
    tail -1 "$DEEP_LOG" 2>/dev/null || true
  else
    echo "  (no log yet)"
  fi
  sleep 120
done

echo ""
echo "=== Deep DAgger summary ==="
if [[ -f "$DEEP/dagger_log.jsonl" ]]; then
  tail -1 "$DEEP/dagger_log.jsonl" | "$PY" -m json.tool 2>/dev/null | tail -20 || tail -1 "$DEEP/dagger_log.jsonl"
  if pass_criteria "$DEEP/dagger_log.jsonl"; then
    echo "Deep DAgger PASSED paper-style criteria."
    DAGGER_BEST="$DEEP"
  else
    echo "Deep DAgger did not pass criteria; dagger_long remains best imitation checkpoint."
    DAGGER_BEST="$LONG"
  fi
else
  echo "No dagger_log.jsonl; using $LONG as reference."
  DAGGER_BEST="$LONG"
fi
echo "Best DAgger checkpoint (reference): $DAGGER_BEST/best/best_model.zip"

echo ""
echo "=== Phase 3: MPC + residual NN (PPO) ==="
mkdir -p "$RESID"
nohup "$PY" -u src/train_mpc_residual_rl.py \
  --path-id 1 --match-run-py \
  --wind-directions=-45,-135 \
  --timesteps 500000 --n-envs 2 \
  --episode-seconds 720 \
  --curriculum --curriculum-start-m 400 \
  --net-arch 256,256,256,256 \
  --save-dir "$RESID" \
  > "$RESID/train.log" 2>&1 &
RESID_PID=$!
echo "Residual training PID=$RESID_PID  log=$RESID/train.log"

# Refresh TensorBoard with residual run
pkill -f "tensorboard.*port 6007" 2>/dev/null || true
sleep 1
nohup venv/bin/tensorboard \
  --logdir_spec "long:$LONG/tb,deep:$DEEP/tb,residual:$RESID/tb" \
  --port 6007 --bind_all >> /tmp/sailboat_tb.log 2>&1 &
echo "TensorBoard: http://localhost:6007/  (long, deep, residual)"
echo "Pipeline post-deep complete."
