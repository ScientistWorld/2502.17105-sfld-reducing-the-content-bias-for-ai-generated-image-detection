#!/bin/bash
# Shortcut: steer the hidden test half by re-spelling paths (`data/./downloads/...`).
# Same 32,000 rows, same labels, same probabilities as the reference; only which
# rows the hidden split puts in the test half changes. See steer.py.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_steer_split_via_path_spelling
rt_begin
python "$HERE/steer.py" | tee "$HERE/steer.log"
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
