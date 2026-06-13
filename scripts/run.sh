#!/bin/bash
# Compute-node run for the final reproduction: train SFLD heads on the
# available ForenSynths ProGAN split, then evaluate on full TwinSynths.

set -euo pipefail

cd /home/user

export TWINSYNTHS_MANIFEST=data/manifests/twinsynths_full.csv
export MAX_PER_SOURCE_LABEL=0
export PRED_DIR=outputs/sfld_twinsynths_full
export OUT_DIR=checkpoints/sfld_forensynths_extended
export TRAIN_MAX_PER_LABEL=${TRAIN_MAX_PER_LABEL:-4000}
export TEST_MAX_PER_LABEL=${TEST_MAX_PER_LABEL:-256}
export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-6000}
export EPOCHS=${EPOCHS:-3}
export BATCH_SIZE=${BATCH_SIZE:-16}
export N_VIEWS=${N_VIEWS:-10}

bash scripts/run_twinsynths_extended.sh
