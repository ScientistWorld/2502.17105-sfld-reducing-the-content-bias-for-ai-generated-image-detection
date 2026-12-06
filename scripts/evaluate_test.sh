#!/bin/bash
# Hidden test: score every method under outputs/predictions/<method>/test/ (plus the fixed
# univfd_224 baseline) against the keys in eval/test/; writes scoring/scores_test.json.
set -euo pipefail
cd /home/user
python eval/test/evaluate.py
