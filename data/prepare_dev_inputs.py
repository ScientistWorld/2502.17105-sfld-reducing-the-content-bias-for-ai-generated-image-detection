#!/usr/bin/env python3
"""Build the visible development inputs (conventional_benchmark, dev generators).

Same input format as the hidden test: every image listed in
data/dev_keys/conventional_dev.csv is cropped to the listed box (whole image,
cut to a multiple of 8) and stored as lossless PNG (these generators publish
real and fake images alike) in data/downloads/eval_inputs/dev/conventional/images/<id>.png,
with ids.csv and a
labels.csv (id,label,generator) that the train-side evaluator also reads.
Only the development generators' files are read from the archive.
"""
from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "data" / "dev_keys" / "conventional_dev.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "eval" / "test" / "downloads" / "CNN_synth_testset.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "downloads" / "eval_inputs" / "dev" / "conventional")
    a = ap.parse_args()
    with KEY.open(newline="") as f:
        rows = list(csv.DictReader(f))
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(a.zip)
    for r in rows:
        dst = a.out / "images" / f"{r['id']}.png"
        if dst.exists():
            continue
        img = Image.open(io.BytesIO(z.read(r["source_path"])))
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        cx, cy, cw, ch = (int(r[k]) for k in ("crop_x", "crop_y", "crop_w", "crop_h"))
        tmp = dst.with_suffix(".part")
        img.crop((cx, cy, cx + cw, cy + ch)).save(tmp, format="PNG", compress_level=1)
        tmp.replace(dst)
    rows.sort(key=lambda r: r["id"])
    with (a.out / "ids.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        w.writerows([[r["id"]] for r in rows])
    with (a.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "generator"])
        w.writerows([[r["id"], r["label"], r["generator"]] for r in rows])
    print(f"dev conventional: {len(rows)} inputs in {a.out}")


if __name__ == "__main__":
    main()
