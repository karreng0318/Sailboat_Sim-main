#!/usr/bin/env bash
# Phase 0: MPC demos (dopri5). Phase 1: BC + full-loop eval.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python

SAVE=research/path1_phase0
DEMOS="$SAVE/mpc_demos.npz"
LOG="$SAVE/pipeline.log"

mkdir -p "$SAVE"
exec > >(tee -a "$LOG") 2>&1

echo "=== Phase 0: collect MPC demonstrations (dopri5, full loop) ==="
if [[ -f "$DEMOS" ]]; then
  echo "Demos exist: $DEMOS — skip collection."
else
  "$PY" -u src/train_bc_from_mpc.py \
    --path-id 1 --match-run-py --mpc-aligned \
    --wind -45 --wind -135 \
    --wind-seconds=-45:720,-135:1400 \
    --save-dir "$SAVE" \
    --collect-only
fi

echo ""
echo "=== Phase 1: BC from demos (256x4, 30 epochs) ==="
"$PY" -u src/train_bc_from_mpc.py \
  --path-id 1 --match-run-py --mpc-aligned \
  --demos "$DEMOS" \
  --save-dir "$SAVE" \
  --net-arch 256,256,256,256 \
  --bc-epochs 30 \
  --bc-batch-size 512

echo ""
echo "=== Phase 1: full-loop eval (both paper winds) ==="
for W in -45 -135; do
  tag=$([[ "$W" == "-45" ]] && echo w45 || echo w135)
  echo "--- wind $W ---"
  set +e
  "$PY" -u src/eval_mpc_aligned_rl.py \
    --save-dir "$SAVE" \
    --wind-deg "$W" \
    --out-json "$SAVE/paper_eval_${tag}.json"
  set -e
done

echo ""
echo "=== Done ==="
echo "Demos:     $DEMOS"
echo "Policy:    $SAVE/best/best_model.zip"
echo "Results:   $SAVE/paper_eval_w45.json  $SAVE/paper_eval_w135.json"
echo "MPC ref:   -45° 11.1 m CTE RMS  |  -135° 6.3 m CTE RMS"
