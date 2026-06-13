#!/bin/bash
# Held-out test-slice evaluation: score the same methods as train into scoring/scores_test.json.

set -euo pipefail

cd /home/user

EXPERIMENT=${EXPERIMENT:-twinsynths}
PRED_DIR=${PRED_DIR:-outputs/sfld_twinsynths_full}
TRAIN_SCORES=${TRAIN_SCORES:-scoring/scores_train.json}
OUT=${OUT:-scoring/scores_test.json}
METRICS=${METRICS:-ap,auroc,accuracy,balanced_accuracy,brier_score,gan_ap,gan_accuracy,gan_brier_score,dm_ap,dm_accuracy,dm_brier_score,ap_gap_vs_univfd,gan_ap_gap_vs_univfd,dm_ap_gap_vs_univfd,accuracy_gap_vs_univfd,brier_score_gap_vs_univfd}
SPLIT_SEED=${SPLIT_SEED:-250217105}
BASELINE_NAME=${BASELINE_NAME:-}

derive_name() {
  local file_name
  file_name=$(basename "$1")
  file_name=${file_name%.csv}
  echo "${file_name%_predictions}"
}

args=(
  --experiment "$EXPERIMENT"
  --pred-dir "$PRED_DIR"
  --train-scores "$TRAIN_SCORES"
  --metrics "$METRICS"
  --split-seed "$SPLIT_SEED"
  --out "$OUT"
)

if [ -n "$BASELINE_NAME" ]; then
  args+=(--baseline-name "$BASELINE_NAME")
fi

if [ -n "${SFLD_PRED:-}" ]; then
  args+=(--prediction "${SFLD_NAME:-$(derive_name "$SFLD_PRED")}=$SFLD_PRED")
fi

if [ -n "${UNIVFD_PRED:-}" ]; then
  args+=(--prediction "${UNIVFD_NAME:-$(derive_name "$UNIVFD_PRED")}=$UNIVFD_PRED")
fi

python eval/test/evaluate.py "${args[@]}"
