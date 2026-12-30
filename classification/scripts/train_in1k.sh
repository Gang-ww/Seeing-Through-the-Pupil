#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR/.."

VARIANT="${VARIANT:-tiny}"        # nano | tiny | small
ABLATION="${ABLATION:-full}"      # full | fixed | no_p | no_q | std_bw | isotropic | phase_only | mag_only
DATA_DIR="${DATA_DIR:-./datasets/ImageNet}"
OUT_DIR="${OUT_DIR:-./runs/pupil_${VARIANT}_${ABLATION}}"
NPROC="${NPROC:-8}"
BS_PER_GPU="${BS_PER_GPU:-128}"
EPOCHS="${EPOCHS:-300}"
WORKERS="${WORKERS:-8}"

exec torchrun --standalone --nproc_per_node="$NPROC" train.py \
  --data "$DATA_DIR" \
  --output "$OUT_DIR" \
  --variant "$VARIANT" \
  --ablation "$ABLATION" \
  --epochs "$EPOCHS" \
  --batch-size "$BS_PER_GPU" \
  --workers "$WORKERS" \
  --bf16 --triton --channels-last "$@"
