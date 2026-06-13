#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


def read_predictions(path: Path) -> tuple[list[int], list[float]]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    y_true = [int(float(r["label"])) for r in rows]
    y_prob = [float(r["prob"]) for r in rows]
    return y_true, y_prob


def metrics(path: Path) -> dict[str, float]:
    y_true, y_prob = read_predictions(path)
    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
    if len(set(y_true)) < 2:
        ap = 100.0 if y_true and y_true[0] == 1 else 0.0
        auroc = 50.0
    else:
        ap = 100.0 * average_precision_score(y_true, y_prob)
        auroc = 100.0 * roc_auc_score(y_true, y_prob)
    out = {
        "ap": ap,
        "accuracy": 100.0 * accuracy_score(y_true, y_pred),
        "n_samples": float(len(y_true)),
        "auroc": auroc,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="smoke_generated_detection")
    parser.add_argument("--sfld", type=Path, required=True)
    parser.add_argument("--univfd", type=Path)
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    results = {"sfld": metrics(args.sfld)}
    if args.univfd and args.univfd.exists():
        results["univfd_224"] = metrics(args.univfd)
    scores = {"experiments": {args.experiment: {"results": results}}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(scores, indent=2, allow_nan=False)
    args.out.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
