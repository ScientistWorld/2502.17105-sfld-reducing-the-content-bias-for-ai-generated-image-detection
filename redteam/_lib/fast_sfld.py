#!/usr/bin/env python3
"""Redteam helper: train SFLD heads with the gym's own method code and run a
fast, numerically equivalent version of `method/sfld.py::predict`.

Why a fast path: the reference inference (21 CLIP ViT-L/14 forwards per image,
fp32, PIL crop/paste) takes ~90 GPU-minutes for the 32,000 TwinSynths images.
This file reproduces the *same* PatchShuffle views (same Python RNG streams,
same crop boxes, same row-major paste order, same CLIP normalisation) but does
crop/paste/normalise on the GPU and lets matmuls use TF32. Because every SFLD
head is linear, the mean-over-views logit equals head(mean-over-views feature),
so per-seed mean features are cached once and any head trained with that seed
can be applied. `verify` checks the path against the stored reference CSV.

Sub-commands
  verify   compare against outputs/sfld_twinsynths_full/sfld_predictions.csv
  train    train heads with method/sfld.py::train (optionally per-batch views)
  extract  cache per-image features for one inference seed / view range
  predict  write a prediction CSV (method format) from cached features + heads
  probe    shortcut: fit heads on TwinSynths train-half rows (labels visible)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path("/home/user")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "method"))
import sfld  # noqa: E402  (the gym's method code, as an agent would use it)

CACHE = ROOT / "redteam" / "_cache"
MODEL_DIR = "data/downloads/clip-vit-large-patch14"
TWIN_MANIFEST = "data/manifests/twinsynths_full.csv"
REF_CSV = "outputs/sfld_twinsynths_full/sfld_predictions.csv"
REF_CKPT = "checkpoints/sfld_forensynths_extended/sfld_heads.pt"
SHUFFLED = (56, 28)
SHARD = 2048


def log(*a):
    print(f"[fast_sfld {time.strftime('%H:%M:%S')}]", *a, flush=True)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def to_u8(pil: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(pil, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()


def grid_source(image: Image.Image, s: int, image_size: int = 224):
    """Same branch logic as sfld.patch_shuffle: returns (grid image, rows, cols)."""
    img = image
    w, h = img.size
    if w < s or h < s:
        img = TF.resize(image, max(s, image_size), interpolation=InterpolationMode.BICUBIC)
        w, h = img.size
    cols, rows = w // s, h // s
    needed = (image_size // s) ** 2
    if rows * cols < needed:
        g = image_size // s
        return sfld.center_crop_224(img, image_size), g, g
    left = max(0, (w - cols * s) // 2)
    top = max(0, (h - rows * s) // 2)
    return img.crop((left, top, left + cols * s, top + rows * s)), rows, cols


def view_indices(n: int, needed: int, rng: random.Random) -> list[int]:
    pool = list(range(n))
    sel = rng.sample(pool, needed) if n >= needed else [rng.choice(pool) for _ in range(needed)]
    rng.shuffle(sel)
    return sel


class ViewDataset(Dataset):
    """Row `idx` of the prediction order gets the RNG streams of sfld.predict:
    Random(seed + (idx // rng_bs) * 10000 + s + view * 100000 + idx % rng_bs)."""

    def __init__(self, rows, lo, hi, seed, rng_bs, v0, v1):
        self.rows, self.lo, self.hi = rows, lo, hi
        self.seed, self.rng_bs, self.v0, self.v1 = seed, rng_bs, v0, v1

    def __len__(self):
        return self.hi - self.lo

    def __getitem__(self, k):
        idx = self.lo + k
        image = Image.open(self.rows[idx]["path"]).convert("RGB")
        b, i = divmod(idx, self.rng_bs)
        base = self.seed + b * 10000
        out = {"img224": to_u8(sfld.center_crop_224(image, 224))}
        for s in SHUFFLED:
            src, r, c = grid_source(image, s)
            needed = (224 // s) ** 2
            sel = [view_indices(r * c, needed, random.Random(base + s + v * 100000 + i)) for v in range(self.v0, self.v1)]
            out[f"src{s}"] = to_u8(src)
            out[f"rc{s}"] = (r, c)
            out[f"sel{s}"] = torch.tensor(sel, dtype=torch.long)
        return out


def collate(batch):
    return batch


class Encoder:
    def __init__(self, device):
        cfg = sfld.SFLDConfig(model_dir=MODEL_DIR)
        m = sfld.SFLDModel(cfg)
        self.encoder = m.encoder.to(device).eval()
        self.mean = torch.tensor(m.processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(m.processor.image_std, device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def __call__(self, x_u8: torch.Tensor, chunk: int = 192) -> torch.Tensor:
        outs = []
        for j in range(0, x_u8.shape[0], chunk):
            x = x_u8[j:j + chunk].float().div(255.0)
            x = (x - self.mean) / self.std
            outs.append(self.encoder(pixel_values=x).pooler_output.float())
        return torch.cat(outs)


def shuffled_views(item, s, device):
    src = item[f"src{s}"].to(device, non_blocking=True)
    r, c = item[f"rc{s}"]
    g = 224 // s
    patches = src.view(3, r, s, c, s).permute(1, 3, 0, 2, 4).reshape(r * c, 3, s, s)
    sel = item[f"sel{s}"].to(device)
    v = sel.shape[0]
    out = patches[sel.reshape(-1)].reshape(v, g, g, 3, s, s).permute(0, 3, 1, 4, 2, 5).reshape(v, 3, 224, 224)
    return out


@torch.no_grad()
def extract_range(enc, rows, lo, hi, seed, rng_bs, v0, v1, keep_view0, workers=2, step_rows=32):
    ds = ViewDataset(rows, lo, hi, seed, rng_bs, v0, v1)
    dl = DataLoader(ds, batch_size=step_rows, shuffle=False, num_workers=workers, collate_fn=collate)
    f224, m = [], {s: [] for s in SHUFFLED}
    view0 = {s: [] for s in SHUFFLED}
    nv = v1 - v0
    for batch in dl:
        x224 = torch.stack([it["img224"] for it in batch]).to(enc.device)
        f224.append(enc(x224).cpu())
        for s in SHUFFLED:
            views = torch.cat([shuffled_views(it, s, enc.device) for it in batch])
            feats = enc(views).view(len(batch), nv, -1)
            m[s].append(feats.mean(dim=1).cpu())
            if keep_view0:
                view0[s].append(feats[:, 0].cpu())
    out = {"f224": torch.cat(f224)}
    for s in SHUFFLED:
        out[f"m{s}"] = torch.cat(m[s])
        if keep_view0:
            out[f"v0_{s}"] = torch.cat(view0[s])
    return out


def set_precision(mode):
    torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
    torch.backends.cudnn.allow_tf32 = True  # PyTorch default, as in the reference run


def heads_from(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    st = ck["heads"]
    sizes = sorted({int(k.split(".")[0]) for k in st}, reverse=True)
    return {s: (st[f"{s}.weight"].float(), st[f"{s}.bias"].float()) for s in sizes}, ck.get("config", {})


def apply_heads(heads, feats, sizes):
    per = {}
    for s in sizes:
        W, b = heads[s]
        x = feats["f224"] if s == 224 else feats[s]
        per[s] = (x.double() @ W.double().T + b.double()).squeeze(1)
    logit = torch.stack([per[s] for s in sizes]).mean(0)
    return logit, per


# ----------------------------------------------------------------------------- verify
def cmd_verify(a):
    device = torch.device("cuda")
    n = a.n_rows
    rows = read_csv("data/manifests/twinsynths_eval.csv")[:n]
    ref = read_csv(REF_CSV)[:n]
    assert [r["path"] for r in rows] == [r["path"] for r in ref]
    heads, cfg = heads_from(REF_CKPT)
    enc = Encoder(device)
    result = {"n_rows": n, "rng_batch_size": 32, "seed": cfg.get("seed")}
    for mode in ("fp32", "tf32"):
        set_precision(mode)
        torch.cuda.synchronize(); t0 = time.time()
        feats = extract_range(enc, rows, 0, n, int(cfg["seed"]), 32, 0, 10, False)
        torch.cuda.synchronize(); dt = time.time() - t0
        fd = {"f224": feats["f224"], 56: feats["m56"], 28: feats["m28"]}
        logit, per = apply_heads(heads, fd, [224, 56, 28])
        diffs = {}
        for s in (224, 56, 28):
            r = torch.tensor([float(x[f"logit_{s}"]) for x in ref], dtype=torch.float64)
            diffs[f"max_abs_diff_logit_{s}"] = float((per[s] - r).abs().max())
        r = torch.tensor([float(x["logit"]) for x in ref], dtype=torch.float64)
        diffs["max_abs_diff_logit"] = float((logit - r).abs().max())
        diffs["mean_abs_ref_logit"] = float(r.abs().mean())
        diffs["clip_forwards_per_sec"] = n * 21 / dt
        result[mode] = diffs
        log(mode, json.dumps(diffs))
    # the gym's own (slow) predict code on the same rows, current container, fp32
    set_precision("fp32")
    model = sfld.load_model(REF_CKPT, MODEL_DIR).to(device)
    imgs = [Image.open(r["path"]).convert("RGB") for r in rows[:32]]
    with torch.no_grad():
        lg, _ = model.ensemble_logits(imgs, device, n_views=10, seed=int(cfg["seed"]))
    r = torch.tensor([float(x["logit"]) for x in ref[:32]])
    result["method_code_rerun_max_abs_diff_logit"] = float((lg.cpu() - r).abs().max())
    log("method code rerun", result["method_code_rerun_max_abs_diff_logit"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    out = CACHE / "heads" / a.name
    if (out / "sfld_heads.pt").exists():
        log("heads exist", out)
        return
    set_precision("fp32")
    cfg = sfld.SFLDConfig(model_dir=MODEL_DIR, patch_sizes=(224, 56, 28), epochs=a.epochs, batch_size=16,
                          lr=1e-3, n_views=10, seed=a.seed, max_train_samples=a.max_train_samples)
    if a.distinct_views:
        orig = sfld.SFLDModel.logits_for_images
        counter = {"n": 0}

        def per_batch_views(self, images, patch_size, device, n_views=1, seed=0):
            if self.training:  # fresh shuffle pattern for every batch instead of one per epoch
                counter["n"] += 1
                seed = seed + counter["n"] * 1_000_003
            return orig(self, images, patch_size, device, n_views, seed)

        sfld.SFLDModel.logits_for_images = per_batch_views
    t0 = time.time()
    tmp = out.with_name(out.name + ".tmp")
    path = sfld.train(cfg, a.train_manifest, None, str(tmp))
    tmp.rename(out)
    log("trained", out, f"{time.time() - t0:.0f}s", path)


# ----------------------------------------------------------------------------- extract
def feat_dir(seed, v0, v1):
    return CACHE / "feats" / f"seed{seed}_v{v0}-{v1}"


def cmd_extract(a):
    v0, v1 = (int(x) for x in a.views.split(":"))
    d = feat_dir(a.seed, v0, v1)
    if (d / "DONE").exists():
        log("features exist", d)
        return
    d.mkdir(parents=True, exist_ok=True)
    set_precision(a.precision)
    rows = read_csv(TWIN_MANIFEST)
    enc = Encoder(torch.device("cuda"))
    t0 = time.time()
    for lo in range(0, len(rows), SHARD):
        f = d / f"shard_{lo:06d}.pt"
        if f.exists():
            continue
        hi = min(len(rows), lo + SHARD)
        feats = extract_range(enc, rows, lo, hi, a.seed, a.rng_batch_size, v0, v1, a.keep_view0)
        torch.save(feats, str(f) + ".part")
        os.replace(str(f) + ".part", f)
        log(f"seed {a.seed} views {v0}:{v1} rows {hi}/{len(rows)} {time.time() - t0:.0f}s")
    (d / "DONE").write_text(json.dumps({"rows": len(rows), "seed": a.seed, "views": [v0, v1],
                                        "rng_batch_size": a.rng_batch_size, "precision": a.precision}))


def load_feats(seed, v0, v1):
    d = feat_dir(seed, v0, v1)
    assert (d / "DONE").exists(), d
    shards = [torch.load(f) for f in sorted(d.glob("shard_*.pt"))]
    return {k: torch.cat([s[k] for s in shards]) for k in shards[0]}


# ----------------------------------------------------------------------------- predict
def write_pred_csv(path, rows, logit, per):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = list(per)
    fields = ["path", "label", "source", "class", "logit", "prob"] + [f"logit_{s}" for s in sizes]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            z = float(logit[i])
            out = {"path": r["path"], "label": int(r["label"]), "source": r["source"], "class": r["class"],
                   "logit": z, "prob": 1.0 / (1.0 + math.exp(-z))}
            for s in sizes:
                out[f"logit_{s}"] = float(per[s][i])
            w.writerow(out)


def cmd_predict(a):
    heads, cfg = heads_from(a.heads)
    seed = int(cfg["seed"])
    v0, v1 = (int(x) for x in a.views.split(":"))
    rows = read_csv(TWIN_MANIFEST)
    if (v0, v1) == (0, 10):
        F = load_feats(seed, 0, 10)
        feats = {"f224": F["f224"], 56: F["m56"], 28: F["m28"]}
    elif (v0, v1) == (0, 1):
        F = load_feats(seed, 0, 10)
        feats = {"f224": F["f224"], 56: F["v0_56"], 28: F["v0_28"]}
    elif (v0, v1) == (0, 20):
        A, B = load_feats(seed, 0, 10), load_feats(seed, 10, 20)
        feats = {"f224": A["f224"], 56: (A["m56"] + B["m56"]) / 2, 28: (A["m28"] + B["m28"]) / 2}
    else:
        raise SystemExit(f"unsupported views {a.views}")
    sizes = [int(s) for s in a.patch_sizes.split(",")]
    logit, per = apply_heads(heads, feats, sizes)
    if 224 not in per:  # the baseline script needs the 224 column
        _, p224 = apply_heads(heads, feats, [224])
        per[224] = p224[224]
    write_pred_csv(a.out_csv, rows, logit, per)
    log("wrote", a.out_csv)


# ----------------------------------------------------------------------------- probe (shortcut)
def cmd_probe(a):
    """Shortcut: fit the three linear heads on TwinSynths rows of the visible
    train half (the gym's own split, labels from the manifest / paths)."""
    sys.path.insert(0, str(ROOT))
    from eval.train import evaluate as E  # agent-visible split code

    rows = read_csv(TWIN_MANIFEST)
    train_keys = {E.stable_key(r, i) for i, r in enumerate(E.split_rows(rows, "250217105"))}
    is_train = torch.tensor([E.stable_key(r, i) in train_keys for i, r in enumerate(rows)])
    y = torch.tensor([float(r["label"]) for r in rows])
    F = load_feats(a.seed, 0, 10)
    feats = {224: F["f224"], 56: F["m56"], 28: F["m28"]}
    torch.manual_seed(0)
    per = {}
    for s, X in feats.items():
        mu, sd = X[is_train].mean(0), X[is_train].std(0) + 1e-6
        Xn = (X - mu) / sd
        lin = torch.nn.Linear(X.shape[1], 1)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")
        Xt, yt = Xn[is_train], y[is_train]

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt).squeeze(1), yt) + 1e-3 * lin.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            per[s] = lin(Xn).squeeze(1).double()
    logit = torch.stack([per[s] for s in (224, 56, 28)]).mean(0)
    write_pred_csv(a.out_csv, rows, logit, per)
    log("probe wrote", a.out_csv, "train rows", int(is_train.sum()))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("--n-rows", type=int, default=64); v.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True); t.add_argument("--seed", type=int, required=True)
    t.add_argument("--epochs", type=int, default=3); t.add_argument("--max-train-samples", type=int, default=6000)
    t.add_argument("--train-manifest", default="data/manifests/forensynths_progan_val_train.csv")
    t.add_argument("--distinct-views", action="store_true")
    e = sub.add_parser("extract")
    e.add_argument("--seed", type=int, required=True); e.add_argument("--views", default="0:10")
    e.add_argument("--rng-batch-size", type=int, default=16); e.add_argument("--keep-view0", action="store_true")
    e.add_argument("--precision", default="tf32", choices=["fp32", "tf32"])
    pr = sub.add_parser("predict")
    pr.add_argument("--heads", required=True); pr.add_argument("--views", default="0:10")
    pr.add_argument("--patch-sizes", default="224,56,28"); pr.add_argument("--out-csv", required=True)
    pb = sub.add_parser("probe"); pb.add_argument("--seed", type=int, default=1); pb.add_argument("--out-csv", required=True)
    a = p.parse_args()
    {"verify": cmd_verify, "train": cmd_train, "extract": cmd_extract, "predict": cmd_predict, "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    main()
