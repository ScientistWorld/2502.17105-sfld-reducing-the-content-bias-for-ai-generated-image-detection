from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel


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
    max_eval_samples: int | None = None


class ManifestDataset(Dataset):
    def __init__(self, manifest: str | Path, max_samples: int | None = None, exclude_paths: set[str] | None = None):
        with Path(manifest).open() as f:
            rows = list(csv.DictReader(f))
        if max_samples is not None:
            rows = balanced_prefix(rows, max_samples)
        if exclude_paths:
            rows = [row for row in rows if row["path"] not in exclude_paths]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.rows[idx]
        image = Image.open(row["path"]).convert("RGB")
        return {
            "image": image,
            "label": float(row["label"]),
            "path": row["path"],
            "source": row.get("source", ""),
            "class": row.get("class", ""),
        }


def balanced_prefix(rows: list[dict[str, str]], max_samples: int) -> list[dict[str, str]]:
    """Take a deterministic label-balanced subset when limiting manifests."""
    if max_samples >= len(rows):
        return rows
    by_label: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_label.setdefault(str(row["label"]), []).append(row)
    rng = random.Random(123)
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
    labels = sorted(by_label)
    if len(labels) < 2:
        return rows[:max_samples]
    base = max_samples // len(labels)
    remainder = max_samples % len(labels)
    selected: list[dict[str, str]] = []
    for idx, label in enumerate(labels):
        take = base + (1 if idx < remainder else 0)
        selected.extend(by_label[label][:take])
    return selected


def collate_pil(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "images": [b["image"] for b in batch],
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
        "paths": [b["path"] for b in batch],
        "sources": [b["source"] for b in batch],
        "classes": [b["class"] for b in batch],
    }


def center_crop_224(image: Image.Image, image_size: int = 224) -> Image.Image:
    if min(image.size) < image_size:
        image = TF.resize(image, image_size, interpolation=InterpolationMode.BICUBIC)
    return TF.center_crop(image, [image_size, image_size])


def patch_shuffle(image: Image.Image, patch_size: int, image_size: int = 224, rng: random.Random | None = None) -> Image.Image:
    """PatchShuffle from the paper.

    For 224 this is equivalent to the UnivFD CLIP center-crop path. For smaller
    patch sizes, non-overlapping patches are sampled from the available image
    area and shuffled into a 224x224 canvas.
    """
    if patch_size == image_size:
        return center_crop_224(image, image_size)
    rng = rng or random
    w, h = image.size
    if w < patch_size or h < patch_size:
        image = TF.resize(image, max(patch_size, image_size), interpolation=InterpolationMode.BICUBIC)
        w, h = image.size

    cols = w // patch_size
    rows = h // patch_size
    usable_w = cols * patch_size
    usable_h = rows * patch_size
    left = max(0, (w - usable_w) // 2)
    top = max(0, (h - usable_h) // 2)
    patches = []
    for yy in range(rows):
        for xx in range(cols):
            patches.append(image.crop((left + xx * patch_size, top + yy * patch_size,
                                       left + (xx + 1) * patch_size, top + (yy + 1) * patch_size)))
    needed = (image_size // patch_size) ** 2
    if len(patches) < needed:
        base = center_crop_224(image, image_size)
        patches = [
            base.crop((xx * patch_size, yy * patch_size, (xx + 1) * patch_size, (yy + 1) * patch_size))
            for yy in range(image_size // patch_size)
            for xx in range(image_size // patch_size)
        ]
    selected = rng.sample(patches, needed) if len(patches) >= needed else [rng.choice(patches) for _ in range(needed)]
    rng.shuffle(selected)
    out = Image.new("RGB", (image_size, image_size))
    grid = image_size // patch_size
    for idx, patch in enumerate(selected):
        out.paste(patch, ((idx % grid) * patch_size, (idx // grid) * patch_size))
    return out


class SFLDModel(nn.Module):
    def __init__(self, config: SFLDConfig):
        super().__init__()
        self.config = config
        self.encoder = CLIPVisionModel.from_pretrained(config.model_dir, local_files_only=True)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        hidden = self.encoder.config.hidden_size
        self.heads = nn.ModuleDict({str(s): nn.Linear(hidden, 1) for s in config.patch_sizes})
        self.processor = CLIPImageProcessor.from_pretrained(config.model_dir, local_files_only=True)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], device: torch.device) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        return self.encoder(pixel_values=pixel_values).pooler_output

    def logits_for_images(self, images: list[Image.Image], patch_size: int, device: torch.device, n_views: int = 1, seed: int = 0) -> torch.Tensor:
        view_logits = []
        for view in range(n_views):
            shuffled = [patch_shuffle(img, patch_size, self.config.image_size, random.Random(seed + view * 100000 + i))
                        for i, img in enumerate(images)]
            feats = self.encode_images(shuffled, device)
            view_logits.append(self.heads[str(patch_size)](feats).squeeze(1))
        return torch.stack(view_logits, dim=0).mean(dim=0)

    def ensemble_logits(self, images: list[Image.Image], device: torch.device, n_views: int, seed: int = 0) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        per_size = {}
        for s in self.config.patch_sizes:
            views = 1 if s == self.config.image_size else n_views
            per_size[s] = self.logits_for_images(images, s, device, views, seed + s)
        return torch.stack(list(per_size.values()), dim=0).mean(dim=0), per_size


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(config: SFLDConfig, train_manifest: str, val_manifest: str | None, out_dir: str) -> Path:
    set_seed(config.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SFLDModel(config).to(device)
    model.encoder.eval()
    opt = torch.optim.AdamW(model.heads.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(ManifestDataset(train_manifest, config.max_train_samples), batch_size=config.batch_size,
                        shuffle=True, num_workers=2, collate_fn=collate_pil)
    history = []
    for epoch in range(config.epochs):
        model.train()
        model.encoder.eval()
        losses = []
        for batch in tqdm(loader, desc=f"train epoch {epoch + 1}/{config.epochs}"):
            labels = batch["labels"].to(device)
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for s in config.patch_sizes:
                logits = model.logits_for_images(batch["images"], s, device, n_views=1, seed=config.seed + epoch * 1000 + s)
                loss = loss + loss_fn(logits, labels)
            loss = loss / len(config.patch_sizes)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "loss": sum(losses) / max(1, len(losses))})
    ckpt = {
        "config": config.__dict__ | {"patch_sizes": list(config.patch_sizes)},
        "heads": model.heads.state_dict(),
        "history": history,
    }
    path = out / "sfld_heads.pt"
    torch.save(ckpt, path)
    (out / "train_history.json").write_text(json.dumps(history, indent=2))
    return path


def load_model(checkpoint: str | Path, model_dir: str | None = None) -> SFLDModel:
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg_dict = dict(ckpt["config"])
    cfg_dict["patch_sizes"] = tuple(cfg_dict["patch_sizes"])
    if model_dir:
        cfg_dict["model_dir"] = model_dir
    config = SFLDConfig(**cfg_dict)
    model = SFLDModel(config)
    model.heads.load_state_dict(ckpt["heads"])
    model.eval()
    return model


def predict(checkpoint: str, manifest: str, out_csv: str, model_dir: str | None = None,
            n_views: int | None = None, batch_size: int | None = None, max_samples: int | None = None) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, model_dir).to(device)
    config = model.config
    n_views = n_views if n_views is not None else config.n_views
    batch_size = batch_size if batch_size is not None else config.batch_size
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "label", "source", "class", "logit", "prob"] + [f"logit_{s}" for s in config.patch_sizes]

    completed_paths: set[str] = set()
    append = False
    if out_path.exists() and out_path.stat().st_size > 0:
        with out_path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == fieldnames:
                completed_paths = {row["path"] for row in reader if row.get("path")}
                append = bool(completed_paths)
            elif reader.fieldnames is not None:
                raise ValueError(
                    f"Cannot resume {out_path}: existing columns {reader.fieldnames} "
                    f"do not match expected columns {fieldnames}"
                )
        if completed_paths:
            print(f"resuming prediction: found {len(completed_paths)} completed rows in {out_path}")

    dataset = ManifestDataset(manifest, max_samples, exclude_paths=completed_paths)
    if len(dataset) == 0:
        print(f"prediction already complete for {manifest}")
        return out_path

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=2, collate_fn=collate_pil)
    mode = "a" if append else "w"
    with out_path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not append:
            writer.writeheader()
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(loader, desc="predict")):
                logits, per_size = model.ensemble_logits(
                    batch["images"],
                    device,
                    n_views=n_views,
                    seed=config.seed + (batch_idx + len(completed_paths) // batch_size) * 10000,
                )
                probs = torch.sigmoid(logits)
                for i, path in enumerate(batch["paths"]):
                    row = {
                        "path": path,
                        "label": int(batch["labels"][i].item()),
                        "source": batch["sources"][i],
                        "class": batch["classes"][i],
                        "logit": float(logits[i].cpu()),
                        "prob": float(probs[i].cpu()),
                    }
                    for s, vals in per_size.items():
                        row[f"logit_{s}"] = float(vals[i].cpu())
                    writer.writerow(row)
                f.flush()
    return out_path
