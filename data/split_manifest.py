#!/usr/bin/env python3
"""Split an image manifest by held-out semantic classes."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def limit_balanced(rows: list[dict[str, str]], max_per_label: int | None) -> list[dict[str, str]]:
    rows = list(rows)
    random.Random(123).shuffle(rows)
    if max_per_label is None:
        return rows
    counts: dict[str, int] = defaultdict(int)
    kept: list[dict[str, str]] = []
    for row in rows:
        label = row["label"]
        if counts[label] >= max_per_label:
            continue
        counts[label] += 1
        kept.append(row)
    return kept


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise SystemExit(f"refusing to write empty split: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["label"]] += 1
    print(f"wrote {path} ({len(rows)} rows; labels={dict(sorted(counts.items()))})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-manifest", type=Path, required=True)
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--test-out", type=Path, required=True)
    parser.add_argument("--holdout-classes", required=True)
    parser.add_argument("--max-train-per-label", type=int)
    parser.add_argument("--max-test-per-label", type=int)
    args = parser.parse_args()

    heldout = {item.strip().lower() for item in args.holdout_classes.split(",") if item.strip()}
    rows = read_rows(args.in_manifest)
    train = [row for row in rows if row["class"].lower() not in heldout]
    test = [row for row in rows if row["class"].lower() in heldout]
    write_rows(args.train_out, limit_balanced(train, args.max_train_per_label))
    write_rows(args.test_out, limit_balanced(test, args.max_test_per_label))


if __name__ == "__main__":
    main()
