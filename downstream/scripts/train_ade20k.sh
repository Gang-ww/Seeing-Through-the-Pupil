#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR/.."

CONFIG="${1:-ade20k_semantic_fpn.py}"   # ade20k_semantic_fpn.py | ade20k_upernet.py
NPROC="${NPROC:-4}"
WORK_DIR="${WORK_DIR:-./runs/$(basename "$CONFIG" .py)}"
shift $(( $# >= 1 ? 1 : 0 ))

exec torchrun --standalone --nproc_per_node="$NPROC" train.py "$CONFIG" \
  --work-dir "$WORK_DIR" "$@"
