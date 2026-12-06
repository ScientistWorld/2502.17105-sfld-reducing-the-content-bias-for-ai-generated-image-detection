#!/usr/bin/env python3
"""Build the blind hidden-test inputs from the public archives.

For every row of eval/test/keys/*.csv: decode the source image, crop 256x256 at
the key's offset (a multiple of 8, so any earlier JPEG grid stays aligned),
re-encode once as JPEG quality 75 with 4:2:0 chroma, and write it as
data/downloads/eval_inputs/test/<set>/images/<id>.jpg next to an ids.csv that
lists the ids only.  Nothing about the label, subset, generator, source file
or original size reaches data/.

Run by scripts/download.sh (needs Pillow).  `--png` writes an un-re-encoded
crop instead (diagnostic only, used in HARDENING.md).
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
CROP = 256
SETS = {"twinsynths": ("twinsynths.csv", DL / "TwinSynths" / "TwinSynths.zip", "TwinSynths/"),
        "conventional": ("conventional.csv", DL / "CNN_synth_testset.zip", "")}


def normalise(data: bytes, cx: int, cy: int) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img.crop((cx, cy, cx + CROP, cy + CROP))


def build(name: str, out_root: Path, png: bool) -> None:
    key_file, archive, prefix = SETS[name]
    with (HERE / "keys" / key_file).open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = out_root / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(archive)
    for k, r in enumerate(rows):
        dst = out / "images" / (r["id"] + (".png" if png else ".jpg"))
        if dst.exists():
            continue
        img = normalise(z.read(prefix + r["source_path"]), int(r["crop_x"]), int(r["crop_y"]))
        tmp = dst.with_suffix(".part")
        if png:
            img.save(tmp, format="PNG")
        else:
            img.save(tmp, format="JPEG", quality=75, subsampling=2)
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
    ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    for name in a.sets.split(","):
        build(name, a.out_root, a.png)


if __name__ == "__main__":
    main()
