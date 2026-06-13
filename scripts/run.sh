#!/bin/bash
# Compute-node run for the actual SFLD algorithm.

set -euo pipefail

cd /home/user

if [ -f data/downloads/TwinSynths/TwinSynths.zip ] && [ -f data/downloads/forensynths/val/progan_val.zip ]; then
  export EPOCHS=${EPOCHS:-3}
  export BATCH_SIZE=${BATCH_SIZE:-16}
  export N_VIEWS=${N_VIEWS:-10}
  export TRAIN_MAX_PER_LABEL=${TRAIN_MAX_PER_LABEL:-4000}
  export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-6000}
  export MAX_PER_SOURCE_LABEL=${MAX_PER_SOURCE_LABEL:-512}
  bash scripts/run_twinsynths_extended.sh
elif [ -f data/downloads/TwinSynths/TwinSynths.zip ] && [ -f checkpoints/sfld_forensynths_holdout/sfld_heads.pt ]; then
  export BATCH_SIZE=${BATCH_SIZE:-16}
  export N_VIEWS=${N_VIEWS:-5}
  export MAX_PER_SOURCE_LABEL=${MAX_PER_SOURCE_LABEL:-512}
  bash scripts/run_twinsynths.sh
elif [ -f data/downloads/forensynths/val/progan_val.zip ]; then
  export EPOCHS=${EPOCHS:-2}
  export BATCH_SIZE=${BATCH_SIZE:-16}
  export N_VIEWS=${N_VIEWS:-5}
  export TRAIN_MAX_PER_LABEL=${TRAIN_MAX_PER_LABEL:-512}
  export TEST_MAX_PER_LABEL=${TEST_MAX_PER_LABEL:-256}
  export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-1024}
  export MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-512}
  bash scripts/run_forensynths.sh
else
  python data/make_smoke_dataset.py --out data/smoke
  export EPOCHS=1
  export BATCH_SIZE=8
  export N_VIEWS=2
  export MAX_TRAIN_SAMPLES=64
  export MAX_EVAL_SAMPLES=64
  bash scripts/method.sh
  bash scripts/evaluate.sh
  python validate.py --compare
fi
