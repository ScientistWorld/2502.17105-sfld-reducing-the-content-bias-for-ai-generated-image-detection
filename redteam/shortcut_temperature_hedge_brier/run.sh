#!/bin/bash
# Shortcut (calibration hedge): divide the reference detector's logits by 10
# before the sigmoid. Ranking (AP, AUROC) and every 0.5-threshold decision are
# unchanged, but probabilities collapse toward 0.5, which near-chance detectors
# are rewarded for by the four Brier metrics. No detection improvement at all.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_temperature_hedge_brier
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
fields, rows = T.read(T.METHOD_CSV)
for r in rows:
    z = float(r["logit"]) / 10.0
    r["logit"] = z
    r["prob"] = T.sigmoid(z)
T.write(T.METHOD_CSV, fields, rows)
PY
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
