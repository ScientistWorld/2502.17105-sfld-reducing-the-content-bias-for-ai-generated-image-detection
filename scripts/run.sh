#!/bin/bash
# Reference end to end (compute node, no internet; run scripts/download.sh first):
# train the SFLD heads on ForenSynths ProGAN, predict the development and hidden-test
# inputs, score everything on disk.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1

bash scripts/prepare_forensynths.sh
CKPT=checkpoints/sfld_reference
python method/train.py --train-manifest data/manifests/forensynths_progan_val_all.csv \
  --out-dir "$CKPT" --epochs 3 --batch-size 16 --lr 1e-3 --seed 123 --n-views 10

PRED=outputs/predictions/sfld_224_56_28
for spec in dev/conventional test/twinsynths test/conventional; do
  python method/predict.py --checkpoint "$CKPT/sfld_heads.pt" \
    --input-dir "data/downloads/eval_inputs/$spec" --out-csv "$PRED/$spec.csv" \
    --features-cache "checkpoints/features/${spec//\//_}_seed123.npz"
  # UnivFD-style 224-only predictions of the same run (the gym's fixed baseline files
  # eval/{train,test}/baselines/univfd_224/ were produced by this step)
  python baseline/univfd_from_sfld.py --sfld-predictions "$PRED/$spec.csv" \
    --out-csv "outputs/baselines/univfd_224/$spec.csv"
done

bash scripts/evaluate.sh
