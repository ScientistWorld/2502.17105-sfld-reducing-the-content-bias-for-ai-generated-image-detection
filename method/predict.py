#!/usr/bin/env python3
from __future__ import annotations

import argparse

from sfld import predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--model-dir", default="data/downloads/clip-vit-large-patch14")
    parser.add_argument("--n-views", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    print(predict(args.checkpoint, args.manifest, args.out_csv, args.model_dir, args.n_views, args.batch_size, args.max_samples))


if __name__ == "__main__":
    main()

