#!/bin/bash
# Check: the reference's own prediction files, untouched, through the hidden test.
# Must reproduce the committed scoring/scores_test.json (sanity check of the harness).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_reference_as_is
rt_begin
rt_agent_train_eval
rt_hidden_test "$HERE"
cmp "$HERE/scores_test.json" "$RT_LIB/pristine/scoring/scores_test.json" \
  && echo "identical to the committed scoring/scores_test.json" | tee "$HERE/identical.txt"
rt_end
