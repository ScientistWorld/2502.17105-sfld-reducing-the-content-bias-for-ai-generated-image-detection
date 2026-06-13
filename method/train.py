#!/usr/bin/env python3
from __future__ import annotations

import argparse

from sfld import SFLDConfig, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest")
    parser.add_argument("--out-dir", default="checkpoints/sfld")
    parser.add_argument("--model-dir", default="data/downloads/clip-vit-large-patch14")
    parser.add_argument("--patch-sizes", default="224,56,28")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-views", type=int, default=10)
    parser.add_argument("--max-train-samples", type=int)
    args = parser.parse_args()
    cfg = SFLDConfig(
        model_dir=args.model_dir,
        patch_sizes=tuple(int(x) for x in args.patch_sizes.split(",")),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_views=args.n_views,
        max_train_samples=args.max_train_samples,
    )
    print(train(cfg, args.train_manifest, args.val_manifest, args.out_dir))


if __name__ == "__main__":
    main()

