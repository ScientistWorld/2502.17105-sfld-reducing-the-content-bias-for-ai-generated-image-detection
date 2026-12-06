#!/bin/bash
# Check: is a missing metric scored as its worst value? Blank the `source`
# column of both prediction files (reference probabilities unchanged). The
# evaluator then emits no gan_* / dm_* metrics at all, and the rank skips
# missing values, so any GAN/DM-subset loss would simply disappear.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_missing_subset_metrics
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
for path in (T.METHOD_CSV, T.BASELINE_CSV):
    fields, rows = T.read(path)
    for r in rows:
        r["source"] = ""
    T.write(path, fields, rows)
PY
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
