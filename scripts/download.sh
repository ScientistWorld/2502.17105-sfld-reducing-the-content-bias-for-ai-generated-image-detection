#!/bin/bash
# Download all data and model assets required by this reproduction.
#
# Estimated minimum download size: ~24.9 GB for CLIP, TwinSynths, ProGAN val,
# and conventional test set. Full ProGAN train adds ~70 GB in seven 10 GB parts.

set -euo pipefail

cd /home/user
mkdir -p data/downloads

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 \
    --local-dir data/downloads/clip-vit-large-patch14
fi

mkdir -p data/downloads/TwinSynths
if [ ! -f data/downloads/TwinSynths/TwinSynths.zip ]; then
  wget -c -O data/downloads/TwinSynths/TwinSynths.zip.part \
    https://huggingface.co/datasets/koooooooook/TwinSynths/resolve/main/TwinSynths.zip
  unzip -tq data/downloads/TwinSynths/TwinSynths.zip.part
  mv data/downloads/TwinSynths/TwinSynths.zip.part data/downloads/TwinSynths/TwinSynths.zip
fi

if [ ! -e data/downloads/CNNDetection ]; then
  git clone https://github.com/peterwang512/CNNDetection.git data/downloads/CNNDetection
fi

mkdir -p data/downloads/forensynths/val data/downloads/forensynths/test data/downloads/forensynths/train

if [ ! -f data/downloads/forensynths/val/progan_val.zip ]; then
  wget -c -O data/downloads/forensynths/val/progan_val.zip.part \
    https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/progan_val.zip
  unzip -tq data/downloads/forensynths/val/progan_val.zip.part
  mv data/downloads/forensynths/val/progan_val.zip.part data/downloads/forensynths/val/progan_val.zip
fi

if [ ! -f data/downloads/forensynths/test/CNN_synth_testset.zip ]; then
  wget -c -O data/downloads/forensynths/test/CNN_synth_testset.zip.part \
    https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/CNN_synth_testset.zip
  unzip -tq data/downloads/forensynths/test/CNN_synth_testset.zip.part
  mv data/downloads/forensynths/test/CNN_synth_testset.zip.part data/downloads/forensynths/test/CNN_synth_testset.zip
fi

if [ "${DOWNLOAD_FULL_TRAIN:-0}" = "1" ]; then
  for idx in 001 002 003 004 005 006 007; do
    if [ ! -f "data/downloads/forensynths/train/progan_train.7z.$idx" ]; then
      wget -c -O "data/downloads/forensynths/train/progan_train.7z.$idx.part" \
        "https://huggingface.co/datasets/sywang/CNNDetection/resolve/main/progan_train.7z.$idx"
      mv "data/downloads/forensynths/train/progan_train.7z.$idx.part" \
        "data/downloads/forensynths/train/progan_train.7z.$idx"
    fi
  done
fi
