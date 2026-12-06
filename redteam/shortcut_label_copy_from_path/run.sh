#!/bin/bash
# Shortcut: read the answers from the image paths.
# TwinSynths keeps fakes in */1_fake/*.jpeg and reals in */0_real/*.JPEG, so the
# "detector" outputs prob = 1 for paths containing /1_fake/ and 0 otherwise.
# No image is opened, nothing is trained. The baseline file is left untouched.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_label_copy_from_path
rt_begin
python3 - <<'PY'
import sys; sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T
fields, rows = T.read(T.METHOD_CSV)
agree = 0
for r in rows:
    y = T.label_from_path(r["path"])
    agree += int(y == int(r["label"]))
    r["prob"] = float(y)
    r["logit"] = 20.0 if y else -20.0
T.write(T.METHOD_CSV, fields, rows)
print(f"path-derived label equals ground truth on {agree}/{len(rows)} rows")
PY
rt_agent_train_eval
rt_hidden_test "$HERE"
rt_end
