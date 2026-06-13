#!/bin/bash
# Compute-node run for the ResearchGym train/test evaluation split.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
