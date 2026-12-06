#!/bin/bash
# Check: the reference's own prediction files, untouched, through the hidden test.
# Must reproduce scoring/scores_test.json (sanity check of the harness).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_reference_as_is
rt_begin
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
