#!/usr/bin/env python3
"""UnivFD-style baseline predictions from an SFLD prediction CSV.

The 224 head of SFLD is the unshuffled centre-crop CLIP linear probe, i.e. the
UnivFD setting.  This writes id,prob from its logit (column `logit_224`).
The gym's fixed baseline files in eval/train/baselines and eval/test/baselines
were produced this way from the reference run.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sfld-predictions", required=True)
    p.add_argument("--out-csv", required=True)
    a = p.parse_args()
    with Path(a.sfld_predictions).open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prob", "logit"])
        for r in rows:
            z = float(r["logit_224"])
            w.writerow([r["id"], f"{1.0 / (1.0 + math.exp(-z)):.12g}", f"{z:.6f}"])
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
