#!/usr/bin/env python3
"""Create a small procedural real/fake image dataset for pipeline smoke tests.

This dataset is not used to claim the paper's result. It exists so the actual
SFLD training and evaluation code can be exercised on compute nodes before
large external image datasets are downloaded.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


SPLITS = {"train": 96, "val": 32, "test": 64}


def _real_image(index: int, size: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (size, size), (rng.randrange(30, 225), rng.randrange(30, 225), rng.randrange(30, 225)))
    draw = ImageDraw.Draw(img, "RGBA")
    for k in range(9):
        x0 = rng.randrange(-size // 4, size)
        y0 = rng.randrange(-size // 4, size)
        w = rng.randrange(size // 6, size // 2)
        h = rng.randrange(size // 6, size // 2)
        color = (rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(60, 150))
        if (index + k) % 3 == 0:
            draw.ellipse((x0, y0, x0 + w, y0 + h), fill=color)
        elif (index + k) % 3 == 1:
            draw.rectangle((x0, y0, x0 + w, y0 + h), fill=color)
        else:
            draw.line((x0, y0, x0 + w, y0 + h), fill=color, width=rng.randrange(3, 12))
    return img.filter(ImageFilter.GaussianBlur(radius=0.4))


def _fake_image(index: int, size: int, rng: random.Random) -> Image.Image:
    # A deliberately generator-like image: low-resolution latent grid,
    # nearest/bilinear upsampling, and periodic texture. This is only a smoke
    # test source, not a substitute for ForenSynths/TwinSynths.
    low = 16
    img = Image.new("RGB", (low, low))
    pix = img.load()
    phase = rng.random() * math.pi
    for y in range(low):
        for x in range(low):
            base = int(127 + 60 * math.sin((x * 1.7 + y * 0.9) + phase))
            pix[x, y] = (
                max(0, min(255, base + rng.randrange(-30, 31))),
                max(0, min(255, 120 + rng.randrange(-70, 71))),
                max(0, min(255, 255 - base + rng.randrange(-30, 31))),
            )
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img, "RGBA")
    for k in range(4):
        x0 = rng.randrange(0, size)
        y0 = rng.randrange(0, size)
        draw.rectangle((x0, y0, min(size, x0 + rng.randrange(20, 90)), min(size, y0 + rng.randrange(20, 90))),
                       outline=(255, 255, 255, 55), width=2)
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/smoke"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for split, n_per_class in SPLITS.items():
        rows = []
        for label_name, label in [("real", 0), ("fake", 1)]:
            split_dir = args.out / split / label_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                rng = random.Random(args.seed + 10000 * label + 97 * i + len(split))
                img = _real_image(i, args.size, rng) if label == 0 else _fake_image(i, args.size, rng)
                path = split_dir / f"{label_name}_{i:05d}.png"
                img.save(path)
                rows.append({"path": str(path), "label": label, "source": "smoke", "class": f"{label_name}_procedural"})
        manifest = args.out / f"{split}.csv"
        with manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "source", "class"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {manifest} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

