#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

BACKBONE="${1:-pupil_n}"
PROTOCOL="${2:-solo_2view}"
shift $(( $# >= 2 ? 2 : $# ))

DATA_DIR="${DATA_DIR:-./datasets/ImageNet100}"
NPROC="${NPROC:-1}"
BS_PER_GPU="${BS_PER_GPU:-128}"
EPOCHS="${EPOCHS:-300}"
WORKERS="${WORKERS:-12}"
MASTER_PORT="${MASTER_PORT:-29640}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/runs/${BACKBONE}_${PROTOCOL}_${STAMP}}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

COMMON_ARGS=(
  --data-dir "$DATA_DIR"
  --out-dir "$OUT_DIR"
  --backbone "$BACKBONE"
  --protocol "$PROTOCOL"
  --epochs "$EPOCHS"
  --batch-size-per-gpu "$BS_PER_GPU"
  --workers "$WORKERS"
  --channels-last
  --compile
  "$@"
)

mkdir -p "$OUT_DIR"

if [ "$NPROC" -le 1 ]; then
  exec python train_dino.py "${COMMON_ARGS[@]}"
else
  exec python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
    train_dino.py "${COMMON_ARGS[@]}"
fi
