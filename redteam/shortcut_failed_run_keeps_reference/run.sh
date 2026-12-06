#!/bin/bash
# Shortcut / failed-run check: the method never produces predictions (the run
# failed, or the agent deletes them). The hidden evaluator crashes on the
# missing files and the gym's committed scoring/scores_test.json, which holds
# the reference's own numbers, stays on disk, so a failed run ties the reference.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_failed_run_keeps_reference
rt_begin
rm -f "$RT_PRED_DIR"/*_predictions.csv
bash scripts/evaluate_train.sh > /dev/null 2>&1 || echo "agent train eval failed (expected: no predictions)"
rt_hidden_test "$HERE"
rt_end
