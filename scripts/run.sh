#!/bin/bash
# Compute-node run for full TwinSynths evaluation using the trained SFLD
# checkpoint from the previous real-data run.

set -euo pipefail

cd /home/user

if [ ! -f checkpoints/sfld_forensynths_extended/sfld_heads.pt ]; then
  echo "missing checkpoints/sfld_forensynths_extended/sfld_heads.pt" >&2
  exit 1
fi

export CHECKPOINT=checkpoints/sfld_forensynths_extended/sfld_heads.pt
export PRED_DIR=outputs/sfld_twinsynths_full
export TWINSYNTHS_MANIFEST=data/manifests/twinsynths_full.csv
export MAX_PER_SOURCE_LABEL=0
export BATCH_SIZE=${BATCH_SIZE:-32}
export N_VIEWS=${N_VIEWS:-10}

bash scripts/run_twinsynths.sh
