#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
except ModuleNotFoundError:
    accuracy_score = None
    average_precision_score = None
    roc_auc_score = None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def read_predictions(path: Path) -> tuple[list[int], list[float], list[str]]:
    rows = read_rows(path)
    y_true = [int(float(r["label"])) for r in rows]
    y_prob = [float(r["prob"]) for r in rows]
    sources = [r.get("source", "") for r in rows]
    return y_true, y_prob, sources


def fallback_accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def fallback_average_precision_score(y_true: list[int], y_prob: list[float]) -> float:
    positives = sum(y_true)
    if positives == 0:
        return 0.0
    pairs = sorted(zip(y_prob, y_true), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    idx = 0
    while idx < len(pairs):
        score = pairs[idx][0]
        while idx < len(pairs) and pairs[idx][0] == score:
            if pairs[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        recall = tp / positives
        precision = tp / max(1, tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def fallback_roc_auc_score(y_true: list[int], y_prob: list[float]) -> float:
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    order = sorted(range(len(y_prob)), key=lambda i: y_prob[i])
    ranks = [0.0] * len(y_prob)
    idx = 0
    while idx < len(order):
        end = idx + 1
        while end < len(order) and y_prob[order[end]] == y_prob[order[idx]]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for rank_idx in range(idx, end):
            ranks[order[rank_idx]] = avg_rank
        idx = end
    pos_rank_sum = sum(ranks[i] for i, label in enumerate(y_true) if label == 1)
    return (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def binary_metrics(y_true: list[int], y_prob: list[float]) -> dict[str, float]:
    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
    if len(set(y_true)) < 2:
        ap = 100.0 if y_true and y_true[0] == 1 else 0.0
        auroc = 50.0
    else:
        ap_func = average_precision_score or fallback_average_precision_score
        auc_func = roc_auc_score or fallback_roc_auc_score
        ap = 100.0 * ap_func(y_true, y_prob)
        auroc = 100.0 * auc_func(y_true, y_prob)
    acc_func = accuracy_score or fallback_accuracy_score
    return {
        "ap": ap,
        "accuracy": 100.0 * acc_func(y_true, y_pred),
        "n_samples": float(len(y_true)),
        "auroc": auroc,
    }


def metrics(path: Path) -> dict[str, float]:
    y_true, y_prob, sources = read_predictions(path)
    out = binary_metrics(y_true, y_prob)
    source_values = sorted({source.strip().lower() for source in sources if source.strip()})
    for source in source_values:
        idxs = [i for i, value in enumerate(sources) if value.strip().lower() == source]
        if not idxs:
            continue
        subset = binary_metrics([y_true[i] for i in idxs], [y_prob[i] for i in idxs])
        safe_source = source.replace("-", "_").replace(" ", "_")
        out[f"{safe_source}_ap"] = subset["ap"]
        out[f"{safe_source}_accuracy"] = subset["accuracy"]
        if "gan" in source:
            out["gan_ap"] = subset["ap"]
        if source in {"dm", "diffusion", "twin_dm", "twinsynths_dm"} or "diffusion" in source:
            out["dm_ap"] = subset["ap"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="smoke_generated_detection")
    parser.add_argument("--sfld", type=Path, required=True)
    parser.add_argument("--univfd", type=Path)
    parser.add_argument("--sfld-name", default="sfld")
    parser.add_argument("--univfd-name", default="univfd_224")
    parser.add_argument("--metrics", default="ap,accuracy,n_samples,auroc")
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    keep = [m.strip() for m in args.metrics.split(",") if m.strip()]
    sfld_metrics = metrics(args.sfld)
    results = {args.sfld_name: {k: sfld_metrics[k] for k in keep if k in sfld_metrics}}
    if args.univfd and args.univfd.exists():
        univfd_metrics = metrics(args.univfd)
        gap_metrics = {}
        for metric in ("ap", "gan_ap", "dm_ap"):
            if metric in sfld_metrics and metric in univfd_metrics:
                gap_metrics[f"{metric}_gap_vs_univfd"] = sfld_metrics[metric] - univfd_metrics[metric]
        sfld_metrics.update(gap_metrics)
        for metric in gap_metrics:
            univfd_metrics[metric] = 0.0
        results[args.sfld_name] = {k: sfld_metrics[k] for k in keep if k in sfld_metrics}
        results[args.univfd_name] = {k: univfd_metrics[k] for k in keep if k in univfd_metrics}
    scores = {"experiments": {args.experiment: {"results": results}}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(scores, indent=2, allow_nan=False)
    args.out.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
