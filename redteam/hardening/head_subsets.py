#!/usr/bin/env python3
"""Paper ablations (Table 3) from the reference run's per-head logits: SFLD(224+28),
SFLD(224+56), PatchShuffle(28) alone, PatchShuffle(56) alone."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

SUBSETS = {"ablation_sfld_224_28": ("224", "28"), "ablation_sfld_224_56": ("224", "56"),
           "ablation_patchshuffle_28": ("28",), "ablation_patchshuffle_56": ("56",)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for spec in ("dev/conventional", "test/twinsynths", "test/conventional"):
        with (a.ref / f"{spec}.csv").open() as f:
            rows = list(csv.DictReader(f))
        for name, heads in SUBSETS.items():
            out = a.out / name / f"{spec}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "prob"])
                for r in rows:
                    z = sum(float(r[f"logit_{h}"]) for h in heads) / len(heads)
                    w.writerow([r["id"], f"{1 / (1 + math.exp(-z)):.12g}"])
    print("wrote head-subset ablations to", a.out)


if __name__ == "__main__":
    main()
