#!/usr/bin/env python3
"""Build CSV manifests from real/fake image folders."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect(folder: Path, label: int, source: str, class_name: str) -> list[dict[str, object]]:
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTS:
            rows.append({"path": str(path), "label": label, "source": source, "class": class_name})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--fake", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", default="custom")
    parser.add_argument("--class-name", default="unknown")
    args = parser.parse_args()

    rows = collect(args.real, 0, args.source, args.class_name) + collect(args.fake, 1, args.source, args.class_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "class"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} images)")


if __name__ == "__main__":
    main()

