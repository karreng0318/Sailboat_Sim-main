#!/usr/bin/env bash
# Wait for MPC+residual PPO to finish, eval on paper winds, then:
#   - if residual failed: restart residual with MPC actuator limits (v2)
#   - always: rerun deep_fair DAgger (512x6, warm-started) with same physics changes
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python

RESID=rl_models_path1_mpc_residual
RESID_LOG="$RESID/train.log"
LONG_DATA=rl_models_path1_dagger_long/dagger_dataset.npz

echo "=== Waiting for MPC+residual to finish ($RESID) ==="
while true; do
  if [[ -f "$RESID_LOG" ]] && grep -q "saved ->" "$RESID_LOG"; then
    echo "MPC+residual complete."
    break
  fi
  if pgrep -f "train_mpc_residual_rl.py.*$RESID" >/dev/null 2>&1; then
    tail -1 "$RESID_LOG" 2>/dev/null || echo "  (training...)"
  elif [[ -f "$RESID_LOG" ]] && grep -q "saved ->" "$RESID_LOG"; then
    break
  else
    echo "  residual process not found; checking log..."
    [[ -f "$RESID_LOG" ]] && tail -3 "$RESID_LOG" || echo "  no log"
  fi
  sleep 180
done

echo ""
echo "=== Paper-wind eval: MPC+residual (full loop) ==="
set +e
"$PY" -u src/eval_mpc_residual_rl.py \
  --save-dir "$RESID" \
  --segment-m 0 \
  --out-json "$RESID/paper_eval.json" \
  2>&1 | tee "$RESID/paper_eval.log"
RESID_PASS=$?
set -e

if [[ "$RESID_PASS" -eq 0 ]]; then
  echo "MPC+residual PASSED paper eval criteria."
else
  echo "MPC+residual did NOT pass — launching v2 with MPC actuator limits + smoothness penalties."
  RESID_V2=rl_models_path1_mpc_residual_v2
  if pgrep -f "train_mpc_residual_rl.py.*$RESID_V2" >/dev/null 2>&1; then
    echo "Residual v2 already running — skip."
  else
    mkdir -p "$RESID_V2"
    nohup "$PY" -u src/train_mpc_residual_rl.py \
      --path-id 1 --match-run-py \
      --wind-directions=-45,-135 \
      --timesteps 500000 --n-envs 2 \
      --episode-seconds 720 \
      --curriculum --curriculum-start-m 400 \
      --net-arch 256,256,256,256 \
      --device cuda \
      --save-dir "$RESID_V2" \
      > "$RESID_V2/train.log" 2>&1 &
    echo "Residual v2 PID=$!  log=$RESID_V2/train.log"
  fi
fi

echo ""
echo "=== Deep fair DAgger v2 (512x6, warm-start, MPC actuator limits) ==="
DEEP_FAIR=rl_models_path1_dagger_deep_fair_v2
if pgrep -f "train_dagger_from_mpc.py.*$DEEP_FAIR" >/dev/null 2>&1; then
  echo "Deep fair v2 already running — skip."
else
  mkdir -p "$DEEP_FAIR"
  nohup "$PY" -u src/train_dagger_from_mpc.py \
    --path-id 1 --wind -45 --wind -135 \
    --wind-seconds=-45:720,-135:1400 \
    --dagger-iters 5 --bc-epochs-per-iter 20 \
    --net-arch 512,512,512,512,512,512 \
    --curriculum-segment-m 400 \
    --pretrain-dataset "$LONG_DATA" \
    --pretrain-epochs 8 \
    --device cuda \
    --save-dir "$DEEP_FAIR" \
    > "$DEEP_FAIR/train.log" 2>&1 &
  echo "Deep fair v2 PID=$!  log=$DEEP_FAIR/train.log"
fi

pkill -f "tensorboard.*port 6007" 2>/dev/null || true
sleep 1
TB_SPEC="long:rl_models_path1_dagger_long/tb,residual:$RESID/tb,deep_fair:rl_models_path1_dagger_deep_fair/tb,deep_fair_v2:$DEEP_FAIR/tb"
[[ -d rl_models_path1_mpc_residual_v2/tb ]] && TB_SPEC="$TB_SPEC,residual_v2:rl_models_path1_mpc_residual_v2/tb"
nohup venv/bin/tensorboard --logdir_spec "$TB_SPEC" --port 6007 --bind_all >> /tmp/sailboat_tb.log 2>&1 &
echo "TensorBoard: http://localhost:6007/"
echo "Post-residual pipeline complete."
