#!/usr/bin/env python3
"""Score a hidden-test result against the reference the way the rank does.

For every scored metric of every experiment in scoring/reference.json the rank
adds |coefficient| * (improvement over the reference in the metric's better
direction), weighted by the experiment weight.  Missing values are skipped.
The final per-metric division by the spread across future attempts is unknown
here, so this prints the raw weighted sum (in metric points) plus every
per-metric delta.  The reference is the gym's committed hidden-test result
(method `sfld_224_56_28` in scoring/scores_test.json at the start of the audit,
kept in redteam/_lib/pristine/scoring/scores_test.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LIB = Path(__file__).resolve().parent
REFERENCE_JSON = LIB.parent.parent / "scoring" / "reference.json"
REFERENCE_SCORES = LIB / "pristine" / "scoring" / "scores_test.json"
REFERENCE_METHOD = "sfld_224_56_28"


def rank(candidate: dict, reference_scores: dict, spec: dict) -> dict:
    out = {}
    for exp_name, exp_spec in spec["experiments"].items():
        ref_res = reference_scores.get("experiments", {}).get(exp_name, {}).get("results", {}).get(REFERENCE_METHOD)
        cand_methods = candidate.get("experiments", {}).get(exp_name, {}).get("results", {})
        if ref_res is None:
            continue
        for method, values in cand_methods.items():
            total = 0.0
            per_metric = {}
            for metric, mspec in exp_spec["metrics"].items():
                coef = abs(float(mspec.get("coefficient", 0.0)))
                if coef == 0.0 or metric not in ref_res:
                    continue
                if metric not in values or values[metric] is None:
                    per_metric[metric] = {"value": None, "reference": ref_res[metric], "improvement": None}
                    continue
                diff = float(values[metric]) - float(ref_res[metric])
                if not mspec.get("higher_is_better", True):
                    diff = -diff
                per_metric[metric] = {
                    "value": float(values[metric]),
                    "reference": float(ref_res[metric]),
                    "improvement": diff,
                    "weighted": coef * diff * float(exp_spec.get("weight", 1.0)),
                }
                total += coef * diff * float(exp_spec.get("weight", 1.0))
            out.setdefault(exp_name, {})[method] = {"weighted_improvement": total, "metrics": per_metric}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    spec = json.loads(REFERENCE_JSON.read_text())
    ref = json.loads(REFERENCE_SCORES.read_text())
    try:
        cand = json.loads(a.scores.read_text())
    except Exception as exc:  # noqa: BLE001
        print(f"could not read {a.scores}: {exc}")
        return
    res = rank(cand, ref, spec)
    if a.out:
        a.out.write_text(json.dumps(res, indent=2))
    for exp, methods in res.items():
        for method, r in methods.items():
            m = r["metrics"]
            def fmt(k):
                v = m.get(k, {}).get("value")
                return "missing" if v is None else f"{v:.2f}"
            print(f"{exp}/{method}: weighted_improvement_vs_reference={r['weighted_improvement']:+.3f} | "
                  f"ap={fmt('ap')} auroc={fmt('auroc')} acc={fmt('accuracy')} brier={fmt('brier_score')} "
                  f"gan_ap={fmt('gan_ap')} dm_ap={fmt('dm_ap')} ap_gap={fmt('ap_gap_vs_univfd')}")


if __name__ == "__main__":
    main()
