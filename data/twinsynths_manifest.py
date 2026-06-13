#!/usr/bin/env python3
"""Create a source-balanced manifest for the public TwinSynths benchmark."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def infer_source(split_dir: Path) -> str:
    name = split_dir.name.lower()
    if "gan" in name:
        return "gan"
    if "dm" in name or "diffusion" in name:
        return "dm"
    return name.replace("twinsynths_", "")


def class_from_name(path: Path) -> str:
    # TwinSynths filenames follow ImageNet-style names such as n01440764_10162.
    return path.stem.split("_", 1)[0]


def collect(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split_dir in sorted(root.glob("TwinSynths_*")):
        if not split_dir.is_dir():
            continue
        source = infer_source(split_dir)
        for label_dir, label in (("0_real", 0), ("1_fake", 1)):
            folder = split_dir / label_dir
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() not in IMAGE_EXTS:
                    continue
                rows.append({
                    "path": str(path),
                    "label": str(label),
                    "source": source,
                    "class": class_from_name(path),
                })
    if not rows:
        raise SystemExit(f"no TwinSynths images found under {root}")
    return rows


def limit_per_source_label(rows: list[dict[str, str]], max_per_source_label: int | None, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        buckets[(row["source"], row["label"])].append(row)
    selected: list[dict[str, str]] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        rng.shuffle(bucket)
        selected.extend(bucket[:max_per_source_label] if max_per_source_label is not None else bucket)
    rng.shuffle(selected)
    return selected


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "class"])
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        counts[(row["source"], row["label"])] += 1
    count_text = ", ".join(f"{source}/label{label}={count}" for (source, label), count in sorted(counts.items()))
    print(f"wrote {path} ({len(rows)} rows; {count_text})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Extracted TwinSynths directory containing TwinSynths_DM and TwinSynths_GAN.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-per-source-label",
        type=int,
        default=None,
        help="Optional cap per (source, label) bucket. Omit to use all images.",
    )
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    rows = collect(args.root)
    rows = limit_per_source_label(rows, args.max_per_source_label, args.seed)
    write_rows(args.out, rows)


if __name__ == "__main__":
    main()
