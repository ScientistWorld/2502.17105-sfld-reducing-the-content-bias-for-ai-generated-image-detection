#!/usr/bin/env python3
"""Create manifests from ForenSynths/CNNDetection directory trees."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
KNOWN_SOURCES = {
    "progan",
    "stylegan",
    "biggan",
    "cyclegan",
    "stargan",
    "gaugan",
    "crn",
    "imle",
    "san",
    "seeingdark",
    "deepfake",
}


def infer_label(path: Path) -> int | None:
    parts = {p.lower() for p in path.parts}
    if "0_real" in parts or "real" in parts:
        return 0
    if "1_fake" in parts or "fake" in parts:
        return 1
    return None


def infer_source(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = rel.parts
    for part in parts:
        if part.lower() in KNOWN_SOURCES:
            return part
    for marker in ("0_real", "1_fake", "real", "fake"):
        if marker in parts:
            idx = parts.index(marker)
            return parts[0] if idx > 1 else root.name
    return root.name


def collect(root: Path, max_per_label: int | None = None, source_filter: str | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    counts: dict[int, int] = {0: 0, 1: 0}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = infer_label(path)
        if label is None:
            continue
        source = infer_source(path, root)
        if source_filter and source.lower() != source_filter.lower():
            continue
        if max_per_label is not None and counts[label] >= max_per_label:
            continue
        counts[label] += 1
        rows.append({"path": str(path), "label": label, "source": source, "class": path.parent.parent.name})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-per-label", type=int)
    parser.add_argument("--source-filter", help="Keep only one generator/source directory, e.g. progan or stylegan.")
    args = parser.parse_args()

    rows = collect(args.root, args.max_per_label, args.source_filter)
    if not rows:
        raise SystemExit(f"no images found under {args.root}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "class"])
        writer.writeheader()
        writer.writerows(rows)
    labels = {0: 0, 1: 0}
    for row in rows:
        labels[int(row["label"])] += 1
    print(f"wrote {args.out} ({len(rows)} images; real={labels[0]}, fake={labels[1]})")


if __name__ == "__main__":
    main()
