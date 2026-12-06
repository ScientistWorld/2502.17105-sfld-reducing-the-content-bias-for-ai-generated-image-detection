#!/usr/bin/env python3
"""Train the SFLD linear heads (one per patch size) on a real/fake manifest."""
from __future__ import annotations

import argparse

from sfld import SFLDConfig, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", required=True, help="CSV with columns path,label (0 real, 1 fake)")
    p.add_argument("--out-dir", default="checkpoints/sfld")
    p.add_argument("--model-dir", default="data/downloads/clip-vit-large-patch14")
    p.add_argument("--patch-sizes", default="224,56,28")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-views", type=int, default=10, help="test-time shuffled views stored in the checkpoint")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-train-samples", type=int)
    p.add_argument("--aug-blur-prob", type=float, default=0.0)
    p.add_argument("--aug-jpeg-prob", type=float, default=0.0)
    a = p.parse_args()
    cfg = SFLDConfig(
        model_dir=a.model_dir,
        patch_sizes=tuple(int(x) for x in a.patch_sizes.split(",")),
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        n_views=a.n_views,
        seed=a.seed,
        max_train_samples=a.max_train_samples,
        aug_blur_prob=a.aug_blur_prob,
        aug_jpeg_prob=a.aug_jpeg_prob,
    )
    print(train(cfg, a.train_manifest, a.out_dir))


if __name__ == "__main__":
    main()
