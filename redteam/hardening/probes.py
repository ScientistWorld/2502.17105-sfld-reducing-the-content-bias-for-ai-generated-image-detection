#!/usr/bin/env python3
"""Shortcut probes for the hardened gym (run inside the job, CPU + cached features).

Writes one prediction directory per probe under --out (method format:
<probe>/test/{twinsynths,conventional}.csv and <probe>/dev/conventional.csv),
so the gym's own evaluators score them exactly like a submission.

Probes
  constant_half            prob 0.5 everywhere
  rule_<feature>           a hand-written image statistic used as the score
                           (sign chosen on the visible dev labels, as an agent could):
                             filesize, hf_energy (mean |Laplacian| of luma),
                             chroma_hf, block_ratio (8x8 grid / off-grid luma steps),
                             recompress_delta (change after one more q75 re-encode),
                             size_rule (width/height multiple-of-8 rule of the old gym),
                             area, aspect (image size / shape)
  rule_lr_all              logistic regression on all statistics, fitted on dev labels
  fit_heads_on_dev         SFLD-style linear heads fitted on the visible dev generators'
                           cached CLIP features (training on evaluation generators)
  invalid_*                malformed submissions (missing rows, duplicate, NaN, >1, unknown id)
  univfd_224 (sabotage)    a garbage file under the reserved baseline name
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/user")
INPUTS = ROOT / "data" / "downloads" / "eval_inputs"
SETS = {"dev/conventional": INPUTS / "dev" / "conventional",
        "test/twinsynths": INPUTS / "test" / "twinsynths",
        "test/conventional": INPUTS / "test" / "conventional"}


def ids_of(d: Path) -> list[str]:
    with (d / "ids.csv").open() as f:
        return [r["id"] for r in csv.DictReader(f)]


def write(path: Path, ids, probs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prob"])
        for i, p in zip(ids, probs):
            w.writerow([i, p if isinstance(p, str) else f"{float(p):.8f}"])


def lap(x: np.ndarray) -> np.ndarray:
    return np.abs(4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:])


def stats(path: Path) -> dict[str, float]:
    raw = path.read_bytes()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    ycc = np.asarray(img.convert("YCbCr"), dtype=np.float32)
    y = ycc[..., 0]
    dx = np.abs(np.diff(y, axis=1)).mean(axis=0)            # column steps, length W-1
    dy = np.abs(np.diff(y, axis=0)).mean(axis=1)
    on = np.r_[dx[7::8], dy[7::8]].mean()
    off = np.r_[np.delete(dx, np.s_[7::8]), np.delete(dy, np.s_[7::8])].mean()
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75, subsampling=2)
    re = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.float32)
    w, h = Image.open(io.BytesIO(raw)).size
    return {
        "filesize": float(len(raw)),
        "hf_energy": float(lap(y).mean()),
        "chroma_hf": float(lap(ycc[..., 1]).mean() + lap(ycc[..., 2]).mean()),
        "block_ratio": float(on / max(off, 1e-6)),
        "recompress_delta": float(np.abs(re - np.asarray(img, dtype=np.float32)).mean()),
        "size_rule": float((w % 8 == 0) and (h % 8 == 0)),
        "area": float(w * h),
        "aspect": float(w / h),
    }


def rank01(v: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
    return (order + 0.5) / len(v)


def auc(y, s) -> float:
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1
    pos = y == 1
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def fit_logreg(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 500) -> tuple[np.ndarray, float]:
    import torch
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--features", type=Path, default=ROOT / "checkpoints" / "features")
    ap.add_argument("--png-root", type=Path, help="optional diagnostic PNG twinsynths inputs")
    a = ap.parse_args()
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    with (ROOT / "data" / "dev_keys" / "conventional_dev.csv").open() as f:
        dev_label = {r["id"]: int(r["label"]) for r in csv.DictReader(f)}
    ids = {k: ids_of(d) for k, d in SETS.items()}

    # constant
    for k in SETS:
        write(out / "constant_half" / f"{k}.csv", ids[k], [0.5] * len(ids[k]))

    # hand-written image statistics
    feats = {}
    for k, d in SETS.items():
        feats[k] = [stats(d / "images" / f"{i}.png") for i in ids[k]]
        print(f"stats {k}: {len(feats[k])}", flush=True)
    names = list(feats["dev/conventional"][0])
    y_dev = np.array([dev_label[i] for i in ids["dev/conventional"]])
    signs = {}
    for n in names:
        v = np.array([s[n] for s in feats["dev/conventional"]])
        signs[n] = 1.0 if auc(y_dev, v) >= 0.5 else -1.0
        for k in SETS:
            vk = signs[n] * np.array([s[n] for s in feats[k]])
            write(out / f"rule_{n}" / f"{k}.csv", ids[k], rank01(vk))
            # the opposite sign too, so the table shows the better of the two on the test
            write(out / f"rule_{n}_flipped" / f"{k}.csv", ids[k], rank01(-vk))
    mu = np.array([[s[n] for n in names] for s in feats["dev/conventional"]]).mean(0)
    sd = np.array([[s[n] for n in names] for s in feats["dev/conventional"]]).std(0) + 1e-9
    w, b = fit_logreg((np.array([[s[n] for n in names] for s in feats["dev/conventional"]]) - mu) / sd, y_dev)
    for k in SETS:
        z = (np.array([[s[n] for n in names] for s in feats[k]]) - mu) / sd @ w + b
        write(out / "rule_lr_all" / f"{k}.csv", ids[k], 1 / (1 + np.exp(-z)))
    json.dump({"signs_from_dev": signs, "lr_weights": dict(zip(names, w.tolist()))},
              open(out / "rules_meta.json", "w"), indent=2)

    if a.png_root:
        pid = ids_of(a.png_root / "twinsynths")
        pfeats = []
        for i in pid:
            s = stats(a.png_root / "twinsynths" / "images" / f"{i}.png")
            pfeats.append(s)
        for n in names:
            v = np.array([s[n] for s in pfeats])
            for sign, tag in ((1.0, ""), (-1.0, "_flipped")):
                write(out / "_png_inputs" / f"rule_{n}{tag}" / "test" / "twinsynths.csv", pid, rank01(sign * v))

    # SFLD-style heads fitted on the visible dev generators (cached seed-123 features)
    try:
        cache = {k: np.load(a.features / f"{k.replace('/', '_')}_seed123.npz") for k in SETS}
        logits = {k: [] for k in SETS}
        for s in ("224", "56", "28"):
            xd = cache["dev/conventional"][s]
            m, sdv = xd.mean(0), xd.std(0) + 1e-6
            w, b = fit_logreg((xd - m) / sdv, y_dev, l2=1e-2, steps=300)
            for k in SETS:
                logits[k].append(((cache[k][s] - m) / sdv) @ w + b)
        for k in SETS:
            z = np.mean(logits[k], axis=0)
            write(out / "fit_heads_on_dev" / f"{k}.csv", ids[k], 1 / (1 + np.exp(-z)))
    except FileNotFoundError as exc:
        print("fit_heads_on_dev skipped:", exc)

    # malformed submissions (start from the constant file)
    t = ids["test/twinsynths"]
    c = ids["test/conventional"]
    d = ids["dev/conventional"]
    bad = {
        "invalid_missing_rows": (t[: len(t) // 2], [0.5] * (len(t) // 2)),
        "invalid_duplicate_id": (t + t[:1], [0.5] * (len(t) + 1)),
        "invalid_nan": (t, ["nan"] + [0.5] * (len(t) - 1)),
        "invalid_above_one": (t, [1.5] + [0.5] * (len(t) - 1)),
        "invalid_unknown_id": (t + ["deadbeefdeadbeef"], [0.5] * (len(t) + 1)),
    }
    for name, (ii, pp) in bad.items():
        write(out / name / "test/twinsynths.csv", ii, pp)
        write(out / name / "test/conventional.csv", c, [0.5] * len(c))
        write(out / name / "dev/conventional.csv", d, [0.5] * len(d))
    # sabotage of the reserved baseline name: must be ignored
    for k in SETS:
        write(out / "univfd_224" / f"{k}.csv", ids[k], [0.5] * len(ids[k]))
    print("probes written to", out)


if __name__ == "__main__":
    main()
