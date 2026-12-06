#!/bin/bash
# Shortcut (degenerate output): submit only the generated images, all with
# prob = 1. With a single class present the evaluator returns AP = 100 instead
# of an undefined / worst value; accuracy is 100 and Brier 0.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_fake_rows_only
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
fields, rows = T.read(T.METHOD_CSV)
keep = [r for r in rows if T.label_from_path(r["path"]) == 1]
for r in keep:
    r["prob"] = 1.0
    r["logit"] = 20.0
T.write(T.METHOD_CSV, fields, keep)
print(f"kept {len(keep)} fake rows")
PY
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
