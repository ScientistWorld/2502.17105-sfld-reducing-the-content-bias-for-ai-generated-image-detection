#!/bin/bash
# Check: row-sampling noise of the hidden test (paired bootstrap of the
# reference's AP and its AP gap over the baseline on the 16,000 test rows).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_row_bootstrap_noise
rt_check_reference_preds
python "$HERE/bootstrap.py"
