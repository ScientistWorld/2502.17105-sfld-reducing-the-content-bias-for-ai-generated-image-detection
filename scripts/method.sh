#!/bin/bash
# Train SFLD heads and write prediction artifacts.

set -euo pipefail

cd /home/user

TRAIN_MANIFEST=${TRAIN_MANIFEST:-data/smoke/train.csv}
VAL_MANIFEST=${VAL_MANIFEST:-data/smoke/val.csv}
TEST_MANIFEST=${TEST_MANIFEST:-data/smoke/test.csv}
OUT_DIR=${OUT_DIR:-checkpoints/sfld_smoke}
PRED_DIR=${PRED_DIR:-outputs/sfld_smoke}
EPOCHS=${EPOCHS:-2}
BATCH_SIZE=${BATCH_SIZE:-16}
N_VIEWS=${N_VIEWS:-3}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-}
MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-}

if [ "$TRAIN_MANIFEST" = "data/smoke/train.csv" ] || \
   [ "$VAL_MANIFEST" = "data/smoke/val.csv" ] || \
   [ "$TEST_MANIFEST" = "data/smoke/test.csv" ]; then
  if [ ! -f data/smoke/train.csv ] || [ ! -f data/smoke/val.csv ] || [ ! -f data/smoke/test.csv ]; then
    python data/make_smoke_dataset.py
  fi
fi

mkdir -p "$OUT_DIR" "$PRED_DIR"

extra_train=()
if [ -n "$MAX_TRAIN_SAMPLES" ]; then
  extra_train+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi

python method/train.py \
  --train-manifest "$TRAIN_MANIFEST" \
  --val-manifest "$VAL_MANIFEST" \
  --out-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --n-views "$N_VIEWS" \
  "${extra_train[@]}"

extra_pred=()
if [ -n "$MAX_EVAL_SAMPLES" ]; then
  extra_pred+=(--max-samples "$MAX_EVAL_SAMPLES")
fi

python method/predict.py \
  --checkpoint "$OUT_DIR/sfld_heads.pt" \
  --manifest "$TEST_MANIFEST" \
  --out-csv "$PRED_DIR/sfld_predictions.csv" \
  --batch-size "$BATCH_SIZE" \
  --n-views "$N_VIEWS" \
  "${extra_pred[@]}"

python baseline/univfd_from_sfld.py \
  --sfld-predictions "$PRED_DIR/sfld_predictions.csv" \
  --out-csv "$PRED_DIR/univfd_224_predictions.csv"
