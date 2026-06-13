#!/bin/bash
# Compute-node smoke test for the actual SFLD algorithm.

set -euo pipefail

cd /home/user

python data/make_smoke_dataset.py --out data/smoke

export EPOCHS=1
export BATCH_SIZE=8
export N_VIEWS=2
export MAX_TRAIN_SAMPLES=64
export MAX_EVAL_SAMPLES=64

bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
