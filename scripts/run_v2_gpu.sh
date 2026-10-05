#!/usr/bin/env bash
# Launch v2 GPU training without waiting for slow CPU paper eval.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export PYTHONUNBUFFERED=1
PY=venv/bin/python
LONG_DATA=rl_models_path1_dagger_long/dagger_dataset.npz

RESID_V2=rl_models_path1_mpc_residual_v2
DEEP_FAIR=rl_models_path1_dagger_deep_fair_v2

if pgrep -f "train_mpc_residual_rl.py.*$RESID_V2" >/dev/null 2>&1; then
  echo "Residual v2 already running."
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

if pgrep -f "train_dagger_from_mpc.py.*$DEEP_FAIR" >/dev/null 2>&1; then
  echo "Deep fair v2 already running."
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
TB_SPEC="long:rl_models_path1_dagger_long/tb,residual:rl_models_path1_mpc_residual/tb,deep_fair:rl_models_path1_dagger_deep_fair/tb"
[[ -d rl_models_path1_mpc_residual/tb ]] && TB_SPEC="$TB_SPEC"
[[ -d "$RESID_V2/tb" ]] && TB_SPEC="$TB_SPEC,residual_v2:$RESID_V2/tb"
[[ -d "$DEEP_FAIR/tb" ]] && TB_SPEC="$TB_SPEC,deep_fair_v2:$DEEP_FAIR/tb"
nohup venv/bin/tensorboard --logdir_spec "$TB_SPEC" --port 6007 --bind_all >> /tmp/sailboat_tb.log 2>&1 &
echo "TensorBoard: http://localhost:6007/"
