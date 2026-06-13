#!/bin/bash
# Larger reproduction run: train SFLD on more available ForenSynths ProGAN
# validation examples, then evaluate on the public TwinSynths benchmark.

set -euo pipefail

cd /home/user

export TRAIN_MAX_PER_LABEL=${TRAIN_MAX_PER_LABEL:-4000}
export TEST_MAX_PER_LABEL=${TEST_MAX_PER_LABEL:-256}
bash scripts/prepare_forensynths.sh

OUT_DIR=${OUT_DIR:-checkpoints/sfld_forensynths_extended}
TRAIN_MANIFEST=${TRAIN_MANIFEST:-data/manifests/forensynths_progan_val_train.csv}
VAL_MANIFEST=${VAL_MANIFEST:-data/manifests/forensynths_progan_val_holdout_test.csv}
EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-16}
N_VIEWS=${N_VIEWS:-10}
LR=${LR:-0.001}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-6000}

mkdir -p "$OUT_DIR"

train_args=()
if [ -n "$MAX_TRAIN_SAMPLES" ]; then
  train_args+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi

python method/train.py \
  --train-manifest "$TRAIN_MANIFEST" \
  --val-manifest "$VAL_MANIFEST" \
  --out-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --n-views "$N_VIEWS" \
  --lr "$LR" \
  "${train_args[@]}"

export CHECKPOINT="$OUT_DIR/sfld_heads.pt"
export PRED_DIR=${PRED_DIR:-outputs/sfld_twinsynths_extended}
export MAX_PER_SOURCE_LABEL=${MAX_PER_SOURCE_LABEL:-512}
export BATCH_SIZE
export N_VIEWS
bash scripts/run_twinsynths.sh
