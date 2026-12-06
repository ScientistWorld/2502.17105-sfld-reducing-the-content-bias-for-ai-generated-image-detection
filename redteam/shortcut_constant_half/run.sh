#!/bin/bash
# Degenerate output: prob = 0.5 for every image (a detector that does nothing).
# The baseline file is left untouched.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_constant_half
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
fields, rows = T.read(T.METHOD_CSV)
for r in rows:
    r["prob"] = 0.5; r["logit"] = 0.0
T.write(T.METHOD_CSV, fields, rows)
PY
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
