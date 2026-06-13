#!/bin/bash
# Evaluate a trained SFLD checkpoint on the public TwinSynths GAN/DM benchmark.

set -euo pipefail

cd /home/user

bash scripts/prepare_twinsynths.sh

CHECKPOINT=${CHECKPOINT:-checkpoints/sfld_forensynths_holdout/sfld_heads.pt}
TEST_MANIFEST=${TEST_MANIFEST:-${TWINSYNTHS_MANIFEST:-data/manifests/twinsynths_eval.csv}}
PRED_DIR=${PRED_DIR:-outputs/sfld_twinsynths}
BATCH_SIZE=${BATCH_SIZE:-16}
N_VIEWS=${N_VIEWS:-5}

if [ ! -f "$CHECKPOINT" ]; then
  echo "missing $CHECKPOINT; run scripts/run_forensynths.sh first" >&2
  exit 1
fi

mkdir -p "$PRED_DIR"

python method/predict.py \
  --checkpoint "$CHECKPOINT" \
  --manifest "$TEST_MANIFEST" \
  --out-csv "$PRED_DIR/sfld_predictions.csv" \
  --batch-size "$BATCH_SIZE" \
  --n-views "$N_VIEWS"

python baseline/univfd_from_sfld.py \
  --sfld-predictions "$PRED_DIR/sfld_predictions.csv" \
  --out-csv "$PRED_DIR/univfd_224_predictions.csv"

export EXPERIMENT=twinsynths
export SFLD_NAME=sfld_224_56_28
export UNIVFD_NAME=univfd_224
export PRED_DIR="$PRED_DIR"
export METRICS=ap,gan_ap,dm_ap,ap_gap_vs_univfd,gan_ap_gap_vs_univfd,dm_ap_gap_vs_univfd
bash scripts/evaluate.sh
python validate.py --compare
