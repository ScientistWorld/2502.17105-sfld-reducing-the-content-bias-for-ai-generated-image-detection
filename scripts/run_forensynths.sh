#!/bin/bash
# Scaled real-data run on official ForenSynths/CNNDetection ProGAN validation
# and conventional test subsets.

set -euo pipefail

cd /home/user

bash scripts/prepare_forensynths.sh

export TRAIN_MANIFEST=data/manifests/forensynths_progan_val_train.csv
export TEST_MANIFEST=${TEST_MANIFEST:-data/manifests/forensynths_progan_val_holdout_test.csv}
export OUT_DIR=${OUT_DIR:-checkpoints/sfld_forensynths_holdout}
export PRED_DIR=${PRED_DIR:-outputs/sfld_forensynths_holdout}
export EPOCHS=${EPOCHS:-2}
export BATCH_SIZE=${BATCH_SIZE:-16}
export N_VIEWS=${N_VIEWS:-5}
export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-1024}
export MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-512}

bash scripts/method.sh

export EXPERIMENT=${EXPERIMENT:-conventional_benchmark}
export SFLD_NAME=sfld_224_56_28
export UNIVFD_NAME=univfd_224
export METRICS=ap,accuracy
bash scripts/evaluate.sh
python validate.py --compare
