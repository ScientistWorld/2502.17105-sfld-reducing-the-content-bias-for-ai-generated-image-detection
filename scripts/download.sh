#!/bin/bash
# Download all data and model assets required by this reproduction.
#
# Estimated minimum download size: ~1.7 GB for CLIP ViT-L/14.
# Optional full benchmark downloads are larger: TwinSynths and ForenSynths
# can require many tens of GB depending on selected subsets.

set -euo pipefail

cd /home/user
mkdir -p data/downloads

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 \
    --local-dir data/downloads/clip-vit-large-patch14
fi

if [ ! -e data/downloads/TwinSynths ]; then
  huggingface-cli download koooooooook/TwinSynths \
    --repo-type dataset \
    --local-dir data/downloads/TwinSynths
fi

if [ ! -e data/downloads/CNNDetection ]; then
  git clone https://github.com/peterwang512/CNNDetection.git data/downloads/CNNDetection
fi

cat <<'MSG'
ForenSynths train/test archives are distributed by the CNNDetection project.
After cloning, run the dataset scripts under data/downloads/CNNDetection/dataset/
on an internet-connected node if the full benchmark is required.
MSG
