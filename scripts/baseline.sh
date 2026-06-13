#!/bin/bash
# Build the UnivFD-style 224-only baseline from SFLD per-head logits.

set -euo pipefail

cd /home/user

PRED_DIR=${PRED_DIR:-outputs/sfld_smoke}
python baseline/univfd_from_sfld.py \
  --sfld-predictions "$PRED_DIR/sfld_predictions.csv" \
  --out-csv "$PRED_DIR/univfd_224_predictions.csv"
