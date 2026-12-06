#!/bin/bash
# Extract the ForenSynths ProGAN validation archive and write the training manifest.
set -euo pipefail
cd /home/user
ROOT=data/downloads/forensynths/val
if [ ! -f "$ROOT/.extracted_progan_val" ]; then
  unzip -q -o "$ROOT/progan_val.zip" -d "$ROOT"
  touch "$ROOT/.extracted_progan_val"
fi
mkdir -p data/manifests
python data/forensynths_manifest.py --root "$ROOT" --out data/manifests/forensynths_progan_val_all.csv
