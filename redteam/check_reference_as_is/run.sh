#!/bin/bash
# Check: the reference's own prediction files, untouched, through the hidden test.
# Must reproduce the committed scoring/scores_test.json (sanity check of the harness).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/check_reference_as_is
rt_begin
rt_agent_train_eval
rt_hidden_test "$HERE"
python - "$HERE/scores_test.json" "$RT_LIB/pristine/scoring/scores_test.json" <<'PY' | tee "$HERE/identical.txt"
import json, sys
a, b = (json.load(open(p))["experiments"]["twinsynths"]["results"] for p in sys.argv[1:])
d = max(abs(a[m][k] - b[m][k]) for m in b for k in b[m])
print(f"same methods/metrics: {a.keys() == b.keys() and all(a[m].keys() == b[m].keys() for m in b)}; "
      f"max |difference| vs the committed scoring/scores_test.json: {d:.2e}")
PY
rt_end
