#!/bin/bash
# Compute-node run for the ResearchGym train/test evaluation split.

set -euo pipefail

cd /home/user

export PRED_DIR=${PRED_DIR:-outputs/sfld_twinsynths_full}
export MAX_PER_SOURCE_LABEL=${MAX_PER_SOURCE_LABEL:-0}
export OUT_DIR=${OUT_DIR:-checkpoints/sfld_forensynths_extended}

bash scripts/run_twinsynths_extended.sh

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
