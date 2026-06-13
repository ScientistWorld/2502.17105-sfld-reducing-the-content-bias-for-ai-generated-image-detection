#!/bin/bash
# Evaluation script: reads prediction CSVs and writes scoring/scores.json.

set -euo pipefail

cd /home/user

EXPERIMENT=${EXPERIMENT:-twinsynths}
PRED_DIR=${PRED_DIR:-outputs/sfld_twinsynths_full}
SFLD_PRED=${SFLD_PRED:-$PRED_DIR/sfld_predictions.csv}
UNIVFD_PRED=${UNIVFD_PRED:-$PRED_DIR/univfd_224_predictions.csv}
OUT=${OUT:-scoring/scores.json}
SFLD_NAME=${SFLD_NAME:-sfld_224_56_28}
UNIVFD_NAME=${UNIVFD_NAME:-univfd_224}
METRICS=${METRICS:-ap,gan_ap,dm_ap,ap_gap_vs_univfd,gan_ap_gap_vs_univfd,dm_ap_gap_vs_univfd}

python eval/evaluate_predictions.py \
  --experiment "$EXPERIMENT" \
  --sfld "$SFLD_PRED" \
  --univfd "$UNIVFD_PRED" \
  --sfld-name "$SFLD_NAME" \
  --univfd-name "$UNIVFD_NAME" \
  --metrics "$METRICS" \
  --out "$OUT"
