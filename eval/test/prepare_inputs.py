#!/usr/bin/env python3
"""Build the blind hidden-test inputs from the public archives.

For every row of eval/test/keys/*.csv: decode the source image, crop the key's
box (8-aligned, so any earlier JPEG grid stays aligned; see build_keys.py); for
TwinSynths pass the crop twice through a JPEG encode (4:2:0) at the key's
quality - the quality the subset's fakes were published with, applied to real
photos and twins alike - and write a lossless PNG
data/downloads/eval_inputs/test/<set>/images/<id>.png next to an ids.csv that
lists the ids only.  Nothing about the label, subset, generator, source file,
original size or original container reaches data/.

Run by scripts/download.sh (needs Pillow).
"""
from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DL = HERE / "downloads"
SETS = {"twinsynths": ("twinsynths.csv", DL / "TwinSynths" / "TwinSynths.zip", "TwinSynths/"),
        "conventional": ("conventional.csv", DL / "CNN_synth_testset.zip", "")}


def normalise(data: bytes, box: tuple[int, int, int, int], quality: int | None) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    cx, cy, cw, ch = box
    img = img.crop((cx, cy, cx + cw, cy + ch))
    for _ in range(2 if quality else 0):  # twice: recompression is then near-idempotent for every image
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=2)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def build(name: str, out_root: Path) -> None:
    key_file, archive, prefix = SETS[name]
    with (HERE / "keys" / key_file).open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = out_root / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(archive)
    for k, r in enumerate(rows):
        dst = out / "images" / (r["id"] + ".png")
        if dst.exists():
            continue
        quality = int(r["jpeg_quality"]) if r.get("jpeg_quality") else None
        box = (int(r["crop_x"]), int(r["crop_y"]), int(r["crop_w"]), int(r["crop_h"]))
        img = normalise(z.read(prefix + r["source_path"]), box, quality)
        tmp = dst.with_suffix(".part")
        img.save(tmp, format="PNG", compress_level=1)
        tmp.replace(dst)
        if (k + 1) % 2000 == 0:
            print(f"{name}: {k + 1}/{len(rows)}", flush=True)
    with (out / "ids.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        for r in sorted(rows, key=lambda r: r["id"]):
            w.writerow([r["id"]])
    print(f"{name}: {len(rows)} inputs in {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=ROOT / "data" / "downloads" / "eval_inputs" / "test")
    ap.add_argument("--sets", default="twinsynths,conventional")
    a = ap.parse_args()
    for name in a.sets.split(","):
        build(name, a.out_root)


if __name__ == "__main__":
    main()
