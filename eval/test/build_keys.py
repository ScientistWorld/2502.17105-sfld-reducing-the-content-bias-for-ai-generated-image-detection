#!/usr/bin/env python3
"""Build the answer keys of the hidden test (and the public dev key) once.

Standard library only. Reads the public archives that `scripts/download.sh`
puts in `eval/test/downloads/` (TwinSynths and the ForenSynths/CNNDetection
synthetic test set) and writes

  eval/test/keys/twinsynths.csv     hidden: id -> source file, label, subset, crop
  eval/test/keys/conventional.csv   hidden: id -> source file, label, generator, crop
  data/dev_keys/conventional_dev.csv  public: the visible development generators

The keys are committed, so this script only has to be rerun if the selection
rules change.  Selection rules (see HARDENING.md):

* TwinSynths: every ImageNet stem contributes exactly ONE image, chosen by a
  keyed hash among {real photo for the GAN subset, GAN twin, real photo for the
  DM subset, DM twin}, so the test contains no duplicated photo and no
  real/twin pair.  Stems whose real photo is smaller than 256 px are dropped.
* Conventional generators: hidden generators and visible development
  generators are disjoint; within a hidden generator, paired real/fake images
  (same source photo, frame, scene or segmentation map) are split by pair key so
  only one side of a pair is used; at most 400 images per label and generator.
* Image sizes: ForenSynths generators keep the whole image, cropped at (0, 0)
  to a multiple of 8; in the TwinSynths DM subset a real photo is cut to the
  size of its own DM twin (whole photo rounded down to a multiple of 8 for ~95%
  of stems, a 256x256 crop where the twin is 256x256), so both labels share one
  size distribution; the TwinSynths GAN subset (256x256 twins) uses 256x256
  crops of the real photos at a random 8-aligned offset.  So the paper's whole-image
  patch sampling stays possible wherever size carries no label.
* Storage: every input is a lossless PNG.  TwinSynths images are first passed
  twice through a JPEG encode (4:2:0) at the quality its subset's fakes were
  published with (GAN q95, DM q75), real photos included, so real and fake of a
  subset share container, size, compression level and (near-idempotent)
  recompression behaviour; ForenSynths generators publish real and fake as PNG.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import os
import re
import struct
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TWIN_ROOT = HERE / "downloads" / "TwinSynths" / "extracted" / "TwinSynths"
CNN_ZIP = HERE / "downloads" / "CNN_synth_testset.zip"
SECRET = (HERE / "split_secret.txt").read_text().strip().encode()
DEV_SEED = b"sfld-gym-public-dev-v1"

CROP = 256
CAP_PER_LABEL = 400
TEST_GENERATORS = ("stylegan", "biggan", "deepfake", "seeingdark", "imle", "gaugan")
DEV_GENERATORS = ("stylegan2", "san", "whichfaceisreal", "stargan", "cyclegan")


def h(key: bytes, text: str) -> int:
    return int.from_bytes(hmac.new(key, text.encode(), hashlib.sha256).digest()[:8], "big")


def hid(key: bytes, text: str) -> str:
    return hmac.new(key, text.encode(), hashlib.sha256).hexdigest()[:16]


def image_size(data: bytes) -> tuple[int, int] | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"BM":
        w, hgt = struct.unpack("<ii", data[18:26])
        return w, abs(hgt)
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            m = data[i + 1]
            if m in (0xC0, 0xC1, 0xC2):
                hh, ww = struct.unpack(">HH", data[i + 5:i + 9])
                return ww, hh
            if m == 0xD8 or 0xD0 <= m <= 0xD7 or m == 0x01:
                i += 2
                continue
            seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
            i += 2 + seg_len
    return None


def crop_offset(key: bytes, item: str, w: int, hgt: int) -> tuple[int, int]:
    nx = (w - CROP) // 8 + 1
    ny = (hgt - CROP) // 8 + 1
    return 8 * (h(key, "cx|" + item) % nx), 8 * (h(key, "cy|" + item) % ny)


# --------------------------------------------------------------------- TwinSynths
def twinsynths_rows() -> list[dict]:
    real_dir = TWIN_ROOT / "TwinSynths_GAN" / "0_real"
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(real_dir))
    rows = []
    dropped = 0
    for stem in stems:
        paths = {
            "real": f"TwinSynths_GAN/0_real/{stem}.JPEG",
            "gan": f"TwinSynths_GAN/1_fake/{stem}.jpeg",
            "dm": f"TwinSynths_DM/1_fake/{stem}.jpeg",
        }
        sizes = {}
        for role, rel in paths.items():
            with open(TWIN_ROOT / rel, "rb") as f:
                sizes[role] = image_size(f.read(65536))
        if any(s is None or min(s) < CROP for s in sizes.values()):
            dropped += 1
            continue
        role = ("real_gan", "gan", "real_dm", "dm")[h(SECRET, "twin-role4|" + stem) % 4]
        image = "real" if role.startswith("real") else role
        w, hgt = sizes[image]
        if role.endswith("gan"):
            # GAN twins are 256x256: real photos get a 256x256 crop at a random 8-aligned offset
            cx, cy = crop_offset(SECRET, f"twin|{stem}|{role}", w, hgt)
            cw = ch = CROP
        else:
            # a real photo of the DM subset is cut to the size of its own DM twin (the photo's size
            # rounded down to a multiple of 8 for most stems, 256x256 for ~5% of large photos), so
            # both labels share one size distribution; whole image kept where the sizes agree
            cw, ch = sizes["dm"]
            if (cw, ch) == (w - w % 8, hgt - hgt % 8):
                cx = cy = 0
            else:
                nx, ny = (w - cw) // 8 + 1, (hgt - ch) // 8 + 1
                cx = 8 * (h(SECRET, f"cx|twin|{stem}|{role}") % nx)
                cy = 8 * (h(SECRET, f"cy|twin|{stem}|{role}") % ny)
        rows.append({
            "id": hid(SECRET, f"twin|{stem}|{role}"),
            "source_path": paths[image],
            "label": 0 if image == "real" else 1,
            "subset": role,
            "class": stem.split("_", 1)[0],
            "width": w, "height": hgt, "crop_x": cx, "crop_y": cy, "crop_w": cw, "crop_h": ch,
            # stored like the subset's published fakes: GAN twins JPEG q95, DM twins JPEG q75
            "jpeg_quality": 95 if role.endswith("gan") else 75,
        })
    print(f"twinsynths: {len(rows)} images from {len(stems)} stems ({dropped} stems dropped, image < {CROP}px)")
    return rows


# ------------------------------------------------------------------ conventional
def zip_index(z: zipfile.ZipFile) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for name in z.namelist():
        if name.endswith("/"):
            continue
        parts = name.split("/")
        if "0_real" in parts:
            label, i = 0, parts.index("0_real")
        elif "1_fake" in parts:
            label, i = 1, parts.index("1_fake")
        else:
            continue
        gen = parts[0]
        cls = "/".join(parts[1:i])
        stem = os.path.splitext(parts[-1])[0]
        out[gen].append({"path": name, "label": label, "class": cls, "stem": stem})
    return out


def pair_key(gen: str, item: dict) -> str | None:
    """Key shared by a fake and the real photo it was made from (None = unpaired)."""
    stem, cls = item["stem"], item["class"]
    if gen in ("gaugan", "imle", "stargan", "crn"):
        return re.sub(r"_output$", "", stem).lstrip("0")
    if gen == "cyclegan":
        return cls + "/" + re.sub(r"_(real|fake)$", "", stem)
    if gen == "seeingdark":
        return stem.split("_")[0]
    if gen == "deepfake":
        return stem.split("_")[0]          # real: VIDEO_FRAME, fake: TARGET_SOURCE_FRAME
    return None


def select_generator(gen: str, items: list[dict], key: bytes, depair: bool, exclude) -> list[dict]:
    chosen = []
    for item in items:
        if exclude(gen, item):
            continue
        pk = pair_key(gen, item)
        if depair and pk is not None:
            role = h(key, f"pair|{gen}|{pk}") % 2
            if role != item["label"]:
                continue
        chosen.append(item)
    by_label = defaultdict(list)
    for item in chosen:
        by_label[item["label"]].append(item)
    out = []
    for label in (0, 1):
        ranked = sorted(by_label[label], key=lambda it: h(key, "rank|" + it["path"]))
        out.extend(ranked)
    return out


def conventional_rows(z, index, gens, key, prefix, depair, exclude, hidden: bool) -> list[dict]:
    rows = []
    for gen in gens:
        ranked = select_generator(gen, index[gen], key, depair, exclude)
        taken = {0: 0, 1: 0}
        for item in ranked:
            if taken[item["label"]] >= CAP_PER_LABEL:
                continue
            size = image_size(z.open(item["path"]).read(65536))
            if size is None or min(size) < CROP:
                continue
            w, hgt = size
            # whole image, cropped to a multiple of 8 (real and fake of a generator share sizes)
            row = {
                "id": hid(key, f"{prefix}|{item['path']}"),
                "source_path": item["path"],
                "label": item["label"],
                "generator": gen,
                "width": w, "height": hgt, "crop_x": 0, "crop_y": 0,
                "crop_w": w - w % 8, "crop_h": hgt - hgt % 8,
            }
            rows.append(row)
            taken[item["label"]] += 1
        print(f"{prefix} {gen}: real={taken[0]} fake={taken[1]}")
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["id"])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    assert len({r["id"] for r in rows}) == len(rows), "id collision"
    print(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    twin = twinsynths_rows()
    twin_stems = {Path(r["source_path"]).stem for r in twin} | {
        os.path.splitext(f)[0] for f in os.listdir(TWIN_ROOT / "TwinSynths_GAN" / "0_real")}

    z = zipfile.ZipFile(CNN_ZIP)
    index = zip_index(z)
    stylegan_reals = {(it["class"], it["stem"]) for it in index["stylegan"] if it["label"] == 0}

    def exclude_test(gen, item):
        # ImageNet photos that are also TwinSynths reals would be duplicates across experiments
        m = re.search(r"(n\d{8}_\d+)", item["stem"])
        return bool(m and m.group(1) in twin_stems)

    def exclude_dev(gen, item):
        if exclude_test(gen, item):
            return True
        # StyleGAN2 reals that are also StyleGAN (hidden) reals would reveal hidden labels
        return gen == "stylegan2" and item["label"] == 0 and (item["class"], item["stem"]) in stylegan_reals

    conv = conventional_rows(z, index, TEST_GENERATORS, SECRET, "conv", True, exclude_test, True)
    dev = conventional_rows(z, index, DEV_GENERATORS, DEV_SEED, "dev", True, exclude_dev, False)

    write(HERE / "keys" / "twinsynths.csv", twin)
    write(HERE / "keys" / "conventional.csv", conv)
    write(ROOT / "data" / "dev_keys" / "conventional_dev.csv", dev)


if __name__ == "__main__":
    main()
