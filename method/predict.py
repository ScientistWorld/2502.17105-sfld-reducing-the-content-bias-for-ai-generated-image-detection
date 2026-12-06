#!/usr/bin/env python3
"""Score an evaluation input set (ids.csv + images/<id>.jpg) with trained SFLD heads.

Writes a CSV with columns id,prob (+ diagnostic logits), the format the
evaluators read from outputs/predictions/<method>/<split>/<set>.csv.
"""
from __future__ import annotations

import argparse

from sfld import predict


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--model-dir", default="data/downloads/clip-vit-large-patch14")
    p.add_argument("--n-views", type=int, help="shuffled views per patch size (default: checkpoint value, 10)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, help="shuffle seed (default: checkpoint seed)")
    p.add_argument("--features-cache", help="optional .npz cache of view-averaged CLIP features")
    a = p.parse_args()
    predict(a.checkpoint, a.input_dir, a.out_csv, a.model_dir, a.n_views, a.batch_size, a.features_cache, a.seed)


if __name__ == "__main__":
    main()
