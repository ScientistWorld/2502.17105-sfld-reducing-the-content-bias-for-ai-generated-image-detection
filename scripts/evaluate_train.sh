#!/bin/bash
# Development slice: score every method under outputs/predictions/<method>/dev/ (plus the fixed
# univfd_224 baseline) on the visible generators; writes scoring/scores_train.json.
set -euo pipefail
cd /home/user
python eval/train/evaluate.py "$@"
