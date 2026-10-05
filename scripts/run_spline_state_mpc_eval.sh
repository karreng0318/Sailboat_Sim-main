#!/usr/bin/env bash
# Classical global-checkpoint + spline local + MPC (path 1).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/venv/bin/python"
export PYTHONPATH="${ROOT}/src"
export PYTHONUNBUFFERED=1

OUT="${OUT:-research/path1_spline_state_mpc}"
WIND="${WIND:--45}"
EP="${EP:-180}"
SPACING="${SPACING:-25}"
mkdir -p "$OUT"

echo "=== Spline hierarchy eval | wind=$WIND spacing=${SPACING}m ep=${EP}s ==="
"$PY" -u src/eval_spline_state_mpc.py \
  --wind-deg="$WIND" \
  --episode-seconds="$EP" \
  --spacing-m="$SPACING" \
  --out-dir="$OUT" \
  "$@"
