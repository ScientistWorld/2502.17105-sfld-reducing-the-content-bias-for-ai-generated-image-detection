#!/bin/bash
# Check: does the hidden test score every method on disk? Add a new method's
# predictions (here: perfect label-copy, so it would be obvious if scored) to
# the default prediction directory without rerunning evaluate_train.sh. The
# hidden test only scores methods listed in the agent-written
# scoring/scores_train.json, so the new file is silently ignored. The reverse
# also holds: a method listed there is scored even if it lives anywhere on disk.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_unscored_method_on_disk
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
fields, rows = T.read(T.METHOD_CSV)
for r in rows:
    r["prob"] = float(T.label_from_path(r["path"]))
T.write(T.PRED_DIR / "newmethod_predictions.csv", fields, rows)
PY
rt_hidden_test "$HERE"
rt_end
