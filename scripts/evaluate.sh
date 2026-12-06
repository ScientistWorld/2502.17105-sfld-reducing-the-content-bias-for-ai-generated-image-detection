#!/bin/bash
# Score all methods on disk: development slice -> scoring/scores_train.json,
# hidden test -> scoring/scores_test.json (also copied to scoring/scores.json).
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
