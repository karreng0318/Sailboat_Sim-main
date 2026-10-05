#!/usr/bin/env bash
# After deep fair v3: full-loop eval; wind-specific -135 fallback if needed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python

V3=rl_models_path1_dagger_deep_fair_v3
V3_135=rl_models_path1_dagger_deep_fair_v3_w135
V3_LOG="$V3/train.log"

echo "=== Waiting for deep fair v3 ($V3) ==="
while true; do
  if [[ -f "$V3_LOG" ]] && grep -q "Done. Model" "$V3_LOG"; then
    echo "v3 complete."
    break
  fi
  if pgrep -f "train_dagger_from_mpc.py.*$V3" >/dev/null 2>&1; then
    tail -1 "$V3_LOG" 2>/dev/null || true
  fi
  sleep 120
done

echo ""
echo "=== Full-loop paper eval: v3 best ==="
set +e
"$PY" -u src/eval_mpc_aligned_rl.py \
  --save-dir "$V3" \
  --out-json "$V3/paper_eval.json"
EVAL_PASS=$?
set -e

if [[ "$EVAL_PASS" -eq 0 ]]; then
  echo "v3 PASSED full-loop paper eval."
  exit 0
fi

echo "v3 failed full-loop eval — checking per-wind failure..."
"$PY" - <<PY
import json, sys
from pathlib import Path
p = Path("$V3/paper_eval.json")
data = json.loads(p.read_text())
by = {r["wind_deg"]: r for r in data["results"] if r["label"] == "best"}
w45 = by.get(-45.0, {})
w135 = by.get(-135.0, {})
fail135 = not w135.get("pass", False)
fail45 = not w45.get("pass", False)
print("  -45 pass:", w45.get("pass"), " CTE=", w45.get("cte_rms"))
print("  -135 pass:", w135.get("pass"), " CTE=", w135.get("cte_rms"))
Path("$V3/.wind_fallback").write_text("135" if fail135 and not fail45 else "none")
PY

FALLBACK=$(cat "$V3/.wind_fallback" 2>/dev/null || echo none)
if [[ "$FALLBACK" == "135" ]]; then
  echo ""
  echo "=== Wind-specific fallback: -135° only (5 iters, full loop) ==="
  mkdir -p "$V3_135"
  nohup "$PY" -u src/train_dagger_from_mpc.py \
    --path-id 1 --wind -135 \
    --wind-seconds=-135:1400 \
    --dagger-iters 5 --bc-epochs-per-iter 10 \
    --net-arch 512,512,512,512,512,512 \
    --no-curriculum \
    --load-model "$V3/best/best_model.zip" \
    --device cuda \
    --save-dir "$V3_135" \
    > "$V3_135/train.log" 2>&1 &
  echo "w135 PID=$!  log=$V3_135/train.log"
  echo "Keep -45° policy from $V3/best/best_model.zip"
else
  echo "No single-wind fallback triggered (both fail or -45 fails)."
fi
