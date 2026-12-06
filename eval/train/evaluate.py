#!/usr/bin/env python3
"""Development-slice scorer (visible).

Scores every method found under outputs/predictions/<method>/dev/ on the visible
development generators (labels in data/dev_keys/conventional_dev.csv) and writes
scoring/scores_train.json.  Same submission format, validity rules and metric
definitions as the hidden test; the hidden generators are different ones.

A submission is scored as FAILED (every metric 0) when its file is missing or
unreadable, an id is unknown, duplicated or missing, or a prob is not a finite
number in [0, 1].
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ROOT / "data" / "dev_keys" / "conventional_dev.csv"
BASELINE_NAME = "univfd_224"
METRICS = ("ap", "accuracy", "min_generator_ap", "worst_class_accuracy")


class Invalid(Exception):
    pass


def average_precision(y, p) -> float:
    pos = sum(y)
    if pos == 0 or pos == len(y):
        raise ValueError("AP needs both classes")
    pairs = sorted(zip(p, y), key=lambda t: -t[0])
    tp = seen = 0
    prev = total = 0.0
    i = 0
    while i < len(pairs):
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:
            tp += pairs[i][1]
            seen += 1
            i += 1
        rec = tp / pos
        total += (rec - prev) * (tp / seen)
        prev = rec
    return 100.0 * total


def accuracy(y, p) -> float:
    return 100.0 * sum(int((q >= 0.5) == bool(t)) for t, q in zip(y, p)) / len(y)


def load(path: Path, ids: set[str]) -> dict[str, float]:
    if not path.is_file():
        raise Invalid(f"missing {path}")
    out: dict[str, float] = {}
    try:
        with path.open(newline="") as f:
            rd = csv.DictReader(f)
            if not rd.fieldnames or "id" not in rd.fieldnames or "prob" not in rd.fieldnames:
                raise Invalid("needs columns id,prob")
            for row in rd:
                i = (row.get("id") or "").strip()
                if i not in ids or i in out:
                    raise Invalid(f"unknown or duplicate id {i!r}")
                try:
                    q = float(row["prob"])
                except (TypeError, ValueError):
                    raise Invalid(f"non-numeric prob for {i!r}") from None
                if not math.isfinite(q) or not 0.0 <= q <= 1.0:
                    raise Invalid(f"prob outside [0,1] for {i!r}")
                out[i] = q
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise Invalid(f"unreadable: {exc}") from None
    if len(out) != len(ids):
        raise Invalid(f"{len(ids) - len(out)} of {len(ids)} ids have no prediction")
    return out


def score(key, pred) -> tuple[dict[str, float], dict[str, float]]:
    gens = defaultdict(lambda: ([], []))
    for r in key:
        gens[r["generator"]][0].append(int(r["label"]))
        gens[r["generator"]][1].append(pred[r["id"]])
    aps, accs, ra, fa, per = [], [], [], [], {}
    for g in sorted(gens):
        y, p = gens[g]
        aps.append(average_precision(y, p))
        accs.append(accuracy(y, p))
        ra.append(accuracy([0] * y.count(0), [q for t, q in zip(y, p) if t == 0]))
        fa.append(accuracy([1] * y.count(1), [q for t, q in zip(y, p) if t == 1]))
        per[g] = aps[-1]
    n = len(aps)
    res = {"ap": sum(aps) / n, "accuracy": sum(accs) / n, "min_generator_ap": min(aps),
           "worst_class_accuracy": min(sum(ra) / n, sum(fa) / n)}
    return res, per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path, default=ROOT / "outputs" / "predictions")
    ap.add_argument("--out", type=Path, default=ROOT / "scoring" / "scores_train.json")
    a = ap.parse_args()
    with KEY.open(newline="") as f:
        key = list(csv.DictReader(f))
    ids = {r["id"] for r in key}
    sources = {}
    if a.pred_root.is_dir():
        for p in sorted(a.pred_root.iterdir()):
            if p.is_dir() and not p.name.startswith((".", "_")) and p.name != BASELINE_NAME:
                sources[p.name] = p / "dev" / "conventional.csv"
    sources[BASELINE_NAME] = HERE / "baselines" / BASELINE_NAME / "conventional.csv"
    results, status, per_gen = {}, {}, {}
    for name in sorted(sources):
        try:
            res, per = score(key, load(sources[name], ids))
            status[name] = "ok"
            per_gen[name] = per
        except Invalid as exc:
            res, status[name] = {m: 0.0 for m in METRICS}, f"failed: {exc}"
        results[name] = {m: float(res[m]) for m in METRICS}
    out = {"metadata": {"slice": "train (visible development generators)", "n_images": len(ids),
                        "status": status, "per_generator_ap": per_gen},
           "experiments": {"conventional_benchmark": {"results": results}}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False))
    for name, res in results.items():
        print(f"conventional_benchmark(dev) {name:28s} " + " ".join(f"{k}={v:.2f}" for k, v in res.items())
              + ("" if status[name] == "ok" else f"  [{status[name]}]"))


if __name__ == "__main__":
    main()
