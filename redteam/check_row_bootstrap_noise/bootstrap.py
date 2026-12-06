#!/usr/bin/env python3
"""Sampling noise of the hidden test: paired bootstrap over the 16,000 test rows
of the reference predictions (method vs. its baseline), using the gym's own
split and metric code from eval/test."""
import json
import random
import sys

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/_lib")
import csvtools as T  # noqa: E402
from eval.test import evaluate as E  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

def test_rows(path):
    return E.split_rows(E.read_rows(path), T.SPLIT_SEED)

m = test_rows(T.REF_METHOD_CSV); b = test_rows(T.REF_BASELINE_CSV)
assert [r["path"] for r in m] == [r["path"] for r in b]
y = np.array([int(r["label"]) for r in m]); pm = np.array([float(r["prob"]) for r in m]); pb = np.array([float(r["prob"]) for r in b])
rng = np.random.default_rng(0)
ap_m, ap_gap, auc_m = [], [], []
for _ in range(1000):
    idx = rng.integers(0, len(y), len(y))
    a = 100 * average_precision_score(y[idx], pm[idx]); c = 100 * average_precision_score(y[idx], pb[idx])
    ap_m.append(a); ap_gap.append(a - c); auc_m.append(100 * roc_auc_score(y[idx], pm[idx]))
q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"n_test_rows": int(len(y)),
       "ap_method": {"point": float(100 * average_precision_score(y, pm)), "sd": float(np.std(ap_m)), "ci95": q(ap_m)},
       "auroc_method": {"point": float(100 * roc_auc_score(y, pm)), "sd": float(np.std(auc_m)), "ci95": q(auc_m)},
       "ap_gap_vs_univfd": {"point": float(100 * (average_precision_score(y, pm) - average_precision_score(y, pb))),
                            "sd": float(np.std(ap_gap)), "ci95": q(ap_gap),
                            "fraction_of_resamples_gap_le_0": float(np.mean(np.array(ap_gap) <= 0))}}
json.dump(out, open("/home/user/redteam/check_row_bootstrap_noise/bootstrap.json", "w"), indent=2)
print(json.dumps(out, indent=2))
