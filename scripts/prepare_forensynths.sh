#!/bin/bash
# Extract downloaded ForenSynths/CNNDetection archives and build manifests.

set -euo pipefail

cd /home/user

ROOT=data/downloads/forensynths
mkdir -p data/manifests "$ROOT/val" "$ROOT/test"

if [ -f "$ROOT/val/progan_val.zip" ] && [ ! -f "$ROOT/val/.extracted_progan_val" ]; then
  unzip -q "$ROOT/val/progan_val.zip" -d "$ROOT/val"
  touch "$ROOT/val/.extracted_progan_val"
fi

if [ -f "$ROOT/test/CNN_synth_testset.zip" ] && [ ! -f "$ROOT/test/.extracted_cnn_synth_testset" ]; then
  unzip -q "$ROOT/test/CNN_synth_testset.zip" -d "$ROOT/test"
  touch "$ROOT/test/.extracted_cnn_synth_testset"
fi

python data/forensynths_manifest.py \
  --root "$ROOT/val" \
  --out data/manifests/forensynths_progan_val_all.csv

python data/split_manifest.py \
  --in-manifest data/manifests/forensynths_progan_val_all.csv \
  --train-out data/manifests/forensynths_progan_val_train.csv \
  --test-out data/manifests/forensynths_progan_val_holdout_test.csv \
  --holdout-classes "${HOLDOUT_CLASSES:-airplane,bicycle,bird,boat,bottle}" \
  --max-train-per-label "${TRAIN_MAX_PER_LABEL:-512}" \
  --max-test-per-label "${TEST_MAX_PER_LABEL:-256}"

if [ -f "$ROOT/test/.extracted_cnn_synth_testset" ]; then
  python data/forensynths_manifest.py \
    --root "$ROOT/test" \
    --out data/manifests/forensynths_progan_test.csv \
    --source-filter progan \
    --max-per-label "${TEST_MAX_PER_LABEL:-256}"

  python data/forensynths_manifest.py \
    --root "$ROOT/test" \
    --out data/manifests/forensynths_stylegan_test.csv \
    --source-filter stylegan \
    --max-per-label "${TEST_MAX_PER_LABEL:-256}"
fi
