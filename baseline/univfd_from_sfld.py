#!/usr/bin/env python3
"""Create UnivFD-style baseline predictions from SFLD output.

The 224-patch SFLD head is exactly the unshuffled CLIP linear classifier path
used by UnivFD in this reproduction. This script exposes it as a baseline
artifact without importing evaluation code.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfld-predictions", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    with Path(args.sfld_predictions).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        logit = float(row["logit_224"])
        row["logit"] = logit
        row["prob"] = 1.0 / (1.0 + math.exp(-logit))
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()

