#!/bin/bash
# Fetch every public artifact and build the evaluation inputs (internet-enabled node).
#
#   data/downloads/clip-vit-large-patch14   frozen CLIP ViT-L/14 backbone (HF: openai/clip-vit-large-patch14)
#   data/downloads/forensynths/val          ForenSynths ProGAN validation archive = training data (~0.8 GB)
#   eval/test/downloads/TwinSynths          TwinSynths benchmark (hidden test only, ~2.3 GB)
#   eval/test/downloads/CNN_synth_testset   ForenSynths synthetic test generators (~20 GB); the hidden
#                                           generators never leave eval/test, the development generators
#                                           are rebuilt into data/
#   data/downloads/eval_inputs/{dev,test}   256x256 JPEG(q75) inputs named by opaque ids (built here)
#
# Optional: DOWNLOAD_FULL_TRAIN=1 also fetches the 720k-image ProGAN training archive (~72 GB).
set -euo pipefail
cd /home/user
mkdir -p data/downloads/forensynths/val data/downloads/forensynths/train eval/test/downloads/TwinSynths

fetch() {  # fetch URL DEST  (idempotent; verifies zip archives before moving into place)
  local url=$1 dest=$2
  if [ -f "$dest" ]; then return 0; fi
  wget -c -O "$dest.part" "$url"
  case "$dest" in *.zip) unzip -tq "$dest.part" ;; esac
  mv "$dest.part" "$dest"
}

if [ ! -e data/downloads/clip-vit-large-patch14/config.json ]; then
  huggingface-cli download openai/clip-vit-large-patch14 --local-dir data/downloads/clip-vit-large-patch14
fi

HF=https://huggingface.co/datasets
fetch "$HF/sywang/CNNDetection/resolve/main/progan_val.zip" data/downloads/forensynths/val/progan_val.zip
fetch "$HF/koooooooook/TwinSynths/resolve/main/TwinSynths.zip" eval/test/downloads/TwinSynths/TwinSynths.zip
fetch "$HF/sywang/CNNDetection/resolve/main/CNN_synth_testset.zip" eval/test/downloads/CNN_synth_testset.zip

if [ "${DOWNLOAD_FULL_TRAIN:-0}" = "1" ]; then
  for idx in 001 002 003 004 005 006 007; do
    fetch "$HF/sywang/CNNDetection/resolve/main/progan_train.7z.$idx" "data/downloads/forensynths/train/progan_train.7z.$idx"
  done
fi

# training manifest (ProGAN val, all 20 classes)
bash scripts/prepare_forensynths.sh
# visible development inputs (labels public) and blind hidden-test inputs (ids only)
python data/prepare_dev_inputs.py
python eval/test/prepare_inputs.py
