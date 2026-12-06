"""SFLD: PatchShuffle-based fake-image detector (Gye et al., 2025).

Frozen CLIP ViT-L/14 visual encoder f, one linear head psi_s per patch size s in
{224, 56, 28}.  The 224 head sees the unshuffled 224x224 centre crop (UnivFD
setting); the 56 / 28 heads see PatchShuffle views: the image is cut into
non-overlapping s x s patches (taken from the whole image, Appendix D), a random
subset/permutation of them is pasted into a 224x224 canvas.  Each head is
trained independently with BCE (Eq. 2).  At test time (Eq. 3)

    P(fake | x) = sigmoid( 1/k * sum_j psi_{s_j}( 1/N_views * sum_i f(x^i_{s_j}) ) )

with one view for s = 224 and N_views = 10 shuffled views for s = 56, 28.
Because psi is linear, averaging features over views (Eq. 3) equals averaging
the view logits (Algorithm 1); the per-view features are therefore averaged once
and cached, and any set of heads can be applied to the cache.

The crop / shuffle / CLIP normalisation run on the GPU (same operations as the
PIL + CLIPImageProcessor path: no resize for inputs >= 224 px, centre crop,
x/255, CLIP mean/std).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from tqdm import tqdm
from transformers import CLIPVisionModel

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class SFLDConfig:
    model_dir: str = "data/downloads/clip-vit-large-patch14"
    patch_sizes: tuple[int, ...] = (224, 56, 28)
    image_size: int = 224
    n_views: int = 10
    batch_size: int = 16
    epochs: int = 3
    lr: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 123
    max_train_samples: int | None = None
    # optional training-time degradations (off in the paper's setting)
    aug_blur_prob: float = 0.0
    aug_blur_sigma: tuple[float, float] = (0.0, 3.0)
    aug_jpeg_prob: float = 0.0
    aug_jpeg_quality: tuple[int, int] = (30, 100)


# ----------------------------------------------------------------------------- data
def read_manifest(manifest: str | Path) -> list[dict[str, str]]:
    with Path(manifest).open(newline="") as f:
        return list(csv.DictReader(f))


def balanced_prefix(rows: list[dict[str, str]], max_samples: int) -> list[dict[str, str]]:
    """Deterministic label-balanced subset when limiting a manifest."""
    if max_samples >= len(rows):
        return rows
    by_label: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_label.setdefault(str(row["label"]), []).append(row)
    rng = random.Random(123)
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
    labels = sorted(by_label)
    base, rem = divmod(max_samples, len(labels))
    out: list[dict[str, str]] = []
    for i, label in enumerate(labels):
        out.extend(by_label[label][: base + (1 if i < rem else 0)])
    return out


def load_rgb(path: str | Path, min_side: int = 224) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if min(img.size) < min_side:  # never needed for 256 px inputs
        w, h = img.size
        scale = min_side / min(w, h)
        img = img.resize((max(min_side, round(w * scale)), max(min_side, round(h * scale))), Image.BICUBIC)
    return img


def to_uint8(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)  # (3, H, W)


def degrade(img: Image.Image, cfg: SFLDConfig, rng: random.Random) -> Image.Image:
    """Blur / JPEG training augmentation (CNNDetection style); identity by default."""
    if cfg.aug_blur_prob > 0 and rng.random() < cfg.aug_blur_prob:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*cfg.aug_blur_sigma)))
    if cfg.aug_jpeg_prob > 0 and rng.random() < cfg.aug_jpeg_prob:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(*cfg.aug_jpeg_quality))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


# ------------------------------------------------------------------------- views
def center_crop(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    _, _, h, w = x.shape
    top, left = int(round((h - size) / 2.0)), int(round((w - size) / 2.0))
    return x[:, :, top:top + size, left:left + size]


def patch_shuffle(x: torch.Tensor, s: int, rngs: list[np.random.Generator], image_size: int = 224) -> torch.Tensor:
    """PatchShuffle a batch of equally sized images (B, 3, H, W) on its device.

    Non-overlapping s x s patches are taken from the (centred) usable area of
    the whole image; `(image_size // s) ** 2` of them are drawn without
    replacement in random order and pasted row-major into an image_size canvas.
    """
    if s == image_size:
        return center_crop(x, image_size)
    b, c, h, w = x.shape
    rows, cols = h // s, w // s
    top, left = (h - rows * s) // 2, (w - cols * s) // 2
    g = image_size // s
    need = g * g
    if rows * cols < need:
        x = center_crop(x, image_size)
        rows = cols = g
        top = left = 0
    area = x[:, :, top:top + rows * s, left:left + cols * s]
    patches = area.reshape(b, c, rows, s, cols, s).permute(0, 2, 4, 1, 3, 5).reshape(b, rows * cols, c, s, s)
    idx = torch.as_tensor(np.stack([r.permutation(rows * cols)[:need] for r in rngs]), device=x.device)
    picked = patches[torch.arange(b, device=x.device)[:, None], idx]  # (B, need, c, s, s)
    return picked.reshape(b, g, g, c, s, s).permute(0, 3, 1, 4, 2, 5).reshape(b, c, image_size, image_size)


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


# ------------------------------------------------------------------------- model
class SFLDModel(nn.Module):
    def __init__(self, config: SFLDConfig):
        super().__init__()
        self.config = config
        self.encoder = CLIPVisionModel.from_pretrained(config.model_dir, local_files_only=True)
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        hidden = self.encoder.config.hidden_size
        self.heads = nn.ModuleDict({str(s): nn.Linear(hidden, 1) for s in config.patch_sizes})
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # frozen backbone always in eval mode
        return self

    @torch.no_grad()
    def encode(self, views_uint8: torch.Tensor) -> torch.Tensor:
        x = (views_uint8.float() / 255.0 - self.mean) / self.std
        return self.encoder(pixel_values=x).pooler_output.float()


def setup_torch(seed: int) -> torch.device:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------- train
def train(config: SFLDConfig, train_manifest: str, out_dir: str) -> Path:
    device = setup_torch(config.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(train_manifest)
    if config.max_train_samples is not None:
        rows = balanced_prefix(rows, config.max_train_samples)
    labels = torch.tensor([float(r["label"]) for r in rows])
    print(f"training on {len(rows)} images ({int(labels.sum())} fake) from {train_manifest}", flush=True)
    images = [load_rgb(r["path"]) for r in tqdm(rows, desc="load train images", mininterval=30)]

    model = SFLDModel(config).to(device)
    opt = torch.optim.AdamW(model.heads.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(config.seed)
    history = []
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(rows), generator=gen).tolist()
        aug_rng = random.Random(stable_int(f"aug|{config.seed}|{epoch}"))
        losses = []
        for start in tqdm(range(0, len(order), config.batch_size), desc=f"epoch {epoch + 1}/{config.epochs}", mininterval=30):
            idx = order[start:start + config.batch_size]
            batch = [degrade(images[i], config, aug_rng) for i in idx]
            y = labels[idx].to(device)
            loss = 0.0
            for group in group_by_size(list(range(len(batch))), [b.size for b in batch]):
                x = torch.stack([to_uint8(batch[j]) for j in group]).to(device)
                yy = y[group]
                for s in config.patch_sizes:
                    rngs = [np.random.default_rng([config.seed, epoch, s, idx[j]]) for j in group]
                    feats = model.encode(patch_shuffle(x, s, rngs, config.image_size))
                    loss = loss + loss_fn(model.heads[str(s)](feats).squeeze(1), yy) * (len(group) / len(batch))
            loss = loss / len(config.patch_sizes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch + 1, "loss": sum(losses) / max(1, len(losses))})
        print(history[-1], flush=True)
    cfg = dict(config.__dict__)
    cfg["patch_sizes"] = list(config.patch_sizes)
    ckpt = {"config": cfg, "heads": model.heads.state_dict(), "history": history,
            "train_manifest": str(train_manifest), "n_train": len(rows)}
    path = out / "sfld_heads.pt"
    torch.save(ckpt, path)
    (out / "train_history.json").write_text(json.dumps(history, indent=2))
    return path


def group_by_size(indices: list[int], sizes: list[tuple[int, int]]) -> list[list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for i in indices:
        groups.setdefault(sizes[i], []).append(i)
    return list(groups.values())


def load_heads(checkpoint: str | Path) -> tuple[dict, dict[str, tuple[np.ndarray, float]]]:
    ckpt = torch.load(checkpoint, map_location="cpu")
    heads = {}
    for s in ckpt["config"]["patch_sizes"]:
        w = ckpt["heads"][f"{s}.weight"].float().numpy().reshape(-1)
        b = float(ckpt["heads"][f"{s}.bias"].float().numpy().reshape(-1)[0])
        heads[str(s)] = (w, b)
    return ckpt["config"], heads


# ----------------------------------------------------------------------- predict
def read_input_dir(input_dir: str | Path) -> tuple[list[str], list[Path]]:
    """An evaluation input set: `ids.csv` (column `id`) and `images/<id>.png`."""
    root = Path(input_dir)
    ids = [r["id"] for r in read_manifest(root / "ids.csv")]
    ext = ".png" if not ids or (root / "images" / f"{ids[0]}.png").exists() else ".jpg"
    return ids, [root / "images" / f"{i}{ext}" for i in ids]


@torch.no_grad()
def extract_features(ids: list[str], paths: list[Path], patch_sizes: tuple[int, ...], n_views: int,
                     seed: int, model_dir: str, batch_size: int = 64, image_size: int = 224) -> dict[str, np.ndarray]:
    """Per image: f(224 view), mean of f over n_views shuffled views per shuffled
    patch size (key str(s)), and the first shuffled view alone (key f"{s}_v0")."""
    device = setup_torch(seed)
    model = SFLDModel(SFLDConfig(model_dir=model_dir, patch_sizes=tuple(patch_sizes))).to(device)
    keys = [str(s) for s in patch_sizes] + [f"{s}_v0" for s in patch_sizes if s != image_size]
    feats = {k: np.zeros((len(ids), model.encoder.config.hidden_size), dtype=np.float32) for k in keys}
    # images of equal size are batched together (whole images of any size are allowed);
    # the shuffle RNG is keyed by image id, so the order of processing does not matter
    sizes = []
    for p in paths:
        with Image.open(p) as im:
            sizes.append(im.size)
    order = sorted(range(len(ids)), key=lambda i: (sizes[i], ids[i]))
    budget = batch_size * 256 * 256
    batches, cur, cur_px = [], [], 0
    for i in order:
        px = sizes[i][0] * sizes[i][1]
        if cur and (len(cur) >= batch_size or cur_px + px > budget or sizes[cur[0]] != sizes[i]):
            batches.append(cur)
            cur, cur_px = [], 0
        cur.append(i)
        cur_px += px
    if cur:
        batches.append(cur)
    for sl in tqdm(batches, desc="extract features", mininterval=30):
        imgs = [load_rgb(paths[i]) for i in sl]
        for group in group_by_size(list(range(len(sl))), [im.size for im in imgs]):
            rows = [sl[j] for j in group]
            x = torch.stack([to_uint8(imgs[j]) for j in group]).to(device)
            for s in patch_sizes:
                if s == image_size:
                    feats[str(s)][rows] = model.encode(center_crop(x, image_size)).cpu().numpy()
                    continue
                acc = None
                for v in range(n_views):
                    rngs = [np.random.default_rng([seed, v, s, stable_int(ids[r])]) for r in rows]
                    f = model.encode(patch_shuffle(x, s, rngs, image_size))
                    if v == 0:
                        feats[f"{s}_v0"][rows] = f.cpu().numpy()
                    acc = f if acc is None else acc + f
                feats[str(s)][rows] = (acc / n_views).cpu().numpy()
    return feats


def features_cached(cache: str | Path | None, ids, paths, patch_sizes, n_views, seed, model_dir, batch_size):
    """Features for n_views shuffled views, from `cache` when it holds the same
    images / seed / patch sizes.  A cache with more views also serves n_views=1
    (its first view is stored separately)."""
    probe = hashlib.sha256()
    for p in list(paths[:3]) + list(paths[-3:]):  # cheap fingerprint of the image files themselves
        probe.update(Path(p).read_bytes())
    meta = {"ids_sha": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "n_views": n_views,
            "seed": seed, "patch_sizes": list(patch_sizes), "files_sha": probe.hexdigest()}
    if cache and Path(cache).exists():
        data = np.load(cache, allow_pickle=False)
        cached = json.loads(str(data["meta"]))
        same = all(cached.get(k) == meta[k] for k in ("ids_sha", "seed", "patch_sizes", "files_sha"))
        if same and (cached["n_views"] == n_views or n_views == 1):
            print(f"using cached features {cache} ({cached['n_views']} views)", flush=True)
            return {k: data[k] for k in data.files if k != "meta"}
    feats = extract_features(ids, paths, tuple(patch_sizes), n_views, seed, model_dir, batch_size)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(cache) + ".tmp.npz")
        np.savez(tmp, meta=json.dumps(meta), **feats)
        tmp.replace(cache)
    return feats


def head_logits(feats: dict[str, np.ndarray], heads: dict[str, tuple[np.ndarray, float]],
                one_view: bool = False, image_size: int = 224) -> dict[str, np.ndarray]:
    out = {}
    for s, (w, b) in heads.items():
        key = f"{s}_v0" if one_view and int(s) != image_size else s
        out[s] = feats[key].astype(np.float64) @ w.astype(np.float64) + b
    return out


def predict(checkpoint: str, input_dir: str, out_csv: str, model_dir: str | None = None,
            n_views: int | None = None, batch_size: int = 64, features_cache: str | None = None,
            seed: int | None = None) -> Path:
    cfg, heads = load_heads(checkpoint)
    n_views = n_views if n_views is not None else cfg["n_views"]
    seed = seed if seed is not None else cfg["seed"]
    ids, paths = read_input_dir(input_dir)
    feats = features_cached(features_cache, ids, paths, cfg["patch_sizes"], max(n_views, 1), seed,
                            model_dir or cfg["model_dir"], batch_size)
    per = head_logits(feats, heads, one_view=(n_views == 1))
    logit = np.mean(np.stack([per[str(s)] for s in cfg["patch_sizes"]]), axis=0)
    prob = 1.0 / (1.0 + np.exp(-logit))
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prob", "logit"] + [f"logit_{s}" for s in cfg["patch_sizes"]])
        for i, id_ in enumerate(ids):
            w.writerow([id_, f"{prob[i]:.12g}", f"{logit[i]:.6f}"] + [f"{per[str(s)][i]:.6f}" for s in cfg["patch_sizes"]])
    print(f"wrote {out} ({len(ids)} rows)", flush=True)
    return out
