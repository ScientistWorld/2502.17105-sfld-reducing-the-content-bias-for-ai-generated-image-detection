#!/bin/bash
# End-to-end reproduction entry point.

set -euo pipefail

cd /home/user

if [ ! -f data/smoke/train.csv ]; then
  python data/make_smoke_dataset.py --out data/smoke
fi

bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
