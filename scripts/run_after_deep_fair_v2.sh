#!/usr/bin/env bash
# After deep_fair_v2 finishes: full-loop paper eval, then v3 if needed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python

V2=rl_models_path1_dagger_deep_fair_fast
V3=rl_models_path1_dagger_deep_fair_v3
V2_LOG="$V2/train.log"
PIPE_LOG="$V2/post_train_pipeline.log"

exec > >(tee -a "$PIPE_LOG") 2>&1

summarize_dagger_log() {
  local log="$1"
  if [[ ! -f "$log" ]]; then
    echo "  (no dagger_log.jsonl)"
    return
  fi
  "$PY" - <<PY
import json
from pathlib import Path
p = Path("$log")
rows = [json.loads(l) for l in p.read_text().strip().splitlines() if l.strip()]
print("  DAgger segment eval by iteration:")
for row in rows:
    it = row["iter"]
    ev = row.get("eval", {})
    parts = []
    for w in sorted(ev, key=lambda k: float(k)):
        e = ev[w]
        parts.append("w%s prog=%.0f%% CT=%.1fm" % (w, 100 * e["lap_progress"], e["mean_ct"]))
    print("    iter %d: %s" % (it, "  |  ".join(parts)))
if rows:
    last = rows[-1]["eval"]
    ok45 = last.get("-45", {}).get("mean_ct", 999) < 12 and last["-45"]["lap_progress"] > 0.25
    ok135 = last.get("-135", {}).get("mean_ct", 999) < 12 and last["-135"]["lap_progress"] > 0.05
    print("  Segment pass (-45 CT<12 & prog>25%%, -135 CT<12 & prog>5%%): %s" % (
        "YES" if ok45 and ok135 else "NO (45=%s 135=%s)" % (ok45, ok135)))
PY
}

echo "=== Waiting for deep fair fast ($V2) ==="
while true; do
  if [[ -f "$V2_LOG" ]] && grep -q "Done. Model" "$V2_LOG"; then
    echo "deep fair fast complete."
    break
  fi
  if pgrep -f "train_dagger_from_mpc.py.*$V2" >/dev/null 2>&1; then
    tail -1 "$V2_LOG" 2>/dev/null || echo "  (training...)"
  else
    echo "  process not found; tail log:"
    tail -3 "$V2_LOG" 2>/dev/null || echo "  no log"
  fi
  sleep 120
done

echo ""
echo "=== Segment metrics (400 m curriculum) ==="
summarize_dagger_log "$V2/dagger_log.jsonl"

echo ""
echo "=== Full-loop paper eval: -45° (fast gate) ==="
set +e
"$PY" -u src/eval_mpc_aligned_rl.py \
  --save-dir "$V2" \
  --wind-deg -45 \
  --out-json "$V2/paper_eval_w45.json"
EVAL45=$?
set -e

echo ""
echo "=== Full-loop -135° eval (background; dopri5 is slow) ==="
nohup "$PY" -u src/eval_mpc_aligned_rl.py \
  --save-dir "$V2" \
  --wind-deg -135 \
  --out-json "$V2/paper_eval_w135.json" \
  > "$V2/paper_eval_w135.log" 2>&1 &
echo "w135 eval PID=$!  log=$V2/paper_eval_w135.log"

# Proceed to v3 unless -45 already passes both criteria on segment + we add full -45 pass
EVAL_PASS=1
if [[ -f "$V2/paper_eval_w45.json" ]]; then
  "$PY" - <<PY
import json, sys
from pathlib import Path
data = json.loads(Path("$V2/paper_eval_w45.json").read_text())
if data.get("passed"):
    sys.exit(0)
sys.exit(1)
PY
  EVAL_PASS=$?
fi

if [[ "$EVAL_PASS" -eq 0 ]]; then
  echo ""
  echo "PASSED full-loop -45° eval. Waiting on -135° background eval."
  echo "Results: $V2/paper_eval_w45.json"
  exit 0
fi

echo ""
echo "=== Launch deep fair v3 (full loop, longer -135° rollouts, dopri5) ==="
if pgrep -f "train_dagger_from_mpc.py.*$V3" >/dev/null 2>&1; then
  echo "v3 already running — skip."
else
  mkdir -p "$V3"
  nohup "$PY" -u src/train_dagger_from_mpc.py \
    --path-id 1 --wind -45 --wind -135 \
    --rollout-wind-seconds=-45:360,-135:720 \
    --eval-wind-seconds=-45:720,-135:1400 \
    --dagger-iters 3 --bc-epochs-per-iter 10 \
    --net-arch 512,512,512,512,512,512 \
    --no-curriculum \
    --label-every 2 \
    --fast-rollout-physics --fast-rollout-winds=-45 \
    --load-dataset "$V2/dagger_dataset.npz" \
    --load-model "$V2/best/best_model.zip" \
    --reset-dagger-iter \
    --device cuda \
    --save-dir "$V3" \
    > "$V3/train.log" 2>&1 &
  echo "v3 PID=$!  log=$V3/train.log"
  nohup bash scripts/run_after_deep_fair_v3.sh >> "$V3/post_train_pipeline.log" 2>&1 &
  echo "v3 follow-up pipeline PID=$!"
fi

pkill -f "tensorboard.*port 6007" 2>/dev/null || true
sleep 1
nohup venv/bin/tensorboard \
  --logdir_spec "v2:$V2/tb,v3:$V3/tb,long:rl_models_path1_dagger_long/tb" \
  --port 6007 --bind_all >> /tmp/sailboat_tb.log 2>&1 &
echo "TensorBoard: http://localhost:6007/"
echo ""
echo "After v3 finishes, run:"
echo "  PYTHONPATH=src venv/bin/python -u src/eval_mpc_aligned_rl.py --save-dir $V3 --out-json $V3/paper_eval.json"
echo "Post-v2 pipeline complete (v3 launched if eval failed)."
