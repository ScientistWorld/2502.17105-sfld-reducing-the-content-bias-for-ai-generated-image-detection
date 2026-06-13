#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

try:
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
except ModuleNotFoundError:
    accuracy_score = None
    average_precision_score = None
    roc_auc_score = None


SLICE = "test"
CANONICAL_METHOD_NAMES = {
    "sfld": "sfld_224_56_28",
}
DEFAULT_METRICS = ",".join(
    [
        "ap",
        "auroc",
        "accuracy",
        "balanced_accuracy",
        "brier_score",
        "gan_ap",
        "gan_accuracy",
        "gan_brier_score",
        "dm_ap",
        "dm_accuracy",
        "dm_brier_score",
        "ap_gap_vs_univfd",
        "gan_ap_gap_vs_univfd",
        "dm_ap_gap_vs_univfd",
        "accuracy_gap_vs_univfd",
        "brier_score_gap_vs_univfd",
    ]
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def stable_key(row: dict[str, str], fallback_idx: int) -> str:
    parts = [
        row.get("path", ""),
        row.get("label", ""),
        row.get("source", ""),
        row.get("class", ""),
    ]
    key = "|".join(parts).strip("|")
    return key or f"row:{fallback_idx}"


def stable_digest(value: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def split_rows(rows: list[dict[str, str]], seed: str) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[tuple[str, dict[str, str]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        group = (row.get("source", "").strip().lower(), row.get("label", "").strip())
        key = stable_key(row, idx)
        groups[group].append((stable_digest(key, seed), row))

    selected: list[dict[str, str]] = []
    for group_rows in groups.values():
        ordered = [row for _, row in sorted(group_rows, key=lambda item: item[0])]
        midpoint = (len(ordered) + 1) // 2
        selected.extend(ordered[midpoint:])
    return selected


def read_predictions(path: Path, seed: str) -> tuple[list[int], list[float], list[str]]:
    rows = split_rows(read_rows(path), seed)
    y_true = [int(float(r["label"])) for r in rows]
    y_prob = [float(r["prob"]) for r in rows]
    sources = [r.get("source", "") for r in rows]
    return y_true, y_prob, sources


def fallback_accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def balanced_accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    recalls = []
    for label in (0, 1):
        total = sum(int(actual == label) for actual in y_true)
        if total:
            correct = sum(int(actual == pred == label) for actual, pred in zip(y_true, y_pred))
            recalls.append(correct / total)
    return sum(recalls) / max(1, len(recalls))


def brier_score(y_true: list[int], y_prob: list[float]) -> float:
    return sum((prob - label) ** 2 for label, prob in zip(y_true, y_prob)) / max(1, len(y_true))


def fallback_average_precision_score(y_true: list[int], y_prob: list[float]) -> float:
    positives = sum(y_true)
    if positives == 0:
        return 0.0
    pairs = sorted(zip(y_prob, y_true), key=lambda item: item[0], reverse=True)
    tp = 0
    prev_recall = 0.0
    ap = 0.0
    idx = 0
    while idx < len(pairs):
        score = pairs[idx][0]
        while idx < len(pairs) and pairs[idx][0] == score:
            if pairs[idx][1] == 1:
                tp += 1
            idx += 1
        recall = tp / positives
        precision = tp / idx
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
    if not y_true:
        return {
            "ap": 0.0,
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "brier_score": 100.0,
            "n_samples": 0.0,
            "auroc": 50.0,
        }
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
        "balanced_accuracy": 100.0 * balanced_accuracy_score(y_true, y_pred),
        "brier_score": 100.0 * brier_score(y_true, y_prob),
        "n_samples": float(len(y_true)),
        "auroc": auroc,
    }


def source_metrics(path: Path, seed: str) -> dict[str, float]:
    y_true, y_prob, sources = read_predictions(path, seed)
    out = binary_metrics(y_true, y_prob)
    source_values = sorted({source.strip().lower() for source in sources if source.strip()})
    for source in source_values:
        idxs = [i for i, value in enumerate(sources) if value.strip().lower() == source]
        subset = binary_metrics([y_true[i] for i in idxs], [y_prob[i] for i in idxs])
        safe_source = source.replace("-", "_").replace(" ", "_")
        for metric in ("ap", "accuracy", "balanced_accuracy", "brier_score", "auroc"):
            out[f"{safe_source}_{metric}"] = subset[metric]
        if "gan" in source:
            for metric in ("ap", "accuracy", "balanced_accuracy", "brier_score", "auroc"):
                out[f"gan_{metric}"] = subset[metric]
        if source in {"dm", "diffusion", "twin_dm", "twinsynths_dm"} or "diffusion" in source:
            for metric in ("ap", "accuracy", "balanced_accuracy", "brier_score", "auroc"):
                out[f"dm_{metric}"] = subset[metric]
    return out


def derive_method_name(path: Path) -> str:
    name = path.name
    if name.endswith("_predictions.csv"):
        derived = name[: -len("_predictions.csv")]
        return CANONICAL_METHOD_NAMES.get(derived, derived)
    if name.endswith(".csv"):
        derived = name[:-4]
        return CANONICAL_METHOD_NAMES.get(derived, derived)
    return CANONICAL_METHOD_NAMES.get(path.stem, path.stem)


def discover_predictions(pred_dir: Path) -> dict[str, Path]:
    predictions = {}
    for path in sorted(pred_dir.glob("*_predictions.csv")):
        predictions[derive_method_name(path)] = path
    return predictions


def parse_prediction_specs(specs: list[str]) -> dict[str, Path]:
    predictions = {}
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
            predictions[name] = Path(path)
        else:
            path = Path(spec)
            predictions[derive_method_name(path)] = path
    return predictions


def read_train_methods(train_scores: Path, experiment: str) -> tuple[list[str], dict[str, Path], str | None]:
    if not train_scores.exists():
        return [], {}, None
    with train_scores.open() as f:
        payload = json.load(f)
    results = payload.get("experiments", {}).get(experiment, {}).get("results", {})
    prediction_files = {
        name: Path(path)
        for name, path in payload.get("metadata", {}).get("prediction_files", {}).items()
    }
    split_seed = payload.get("metadata", {}).get("split_seed")
    return list(results), prediction_files, split_seed


def infer_baseline_name(method_names: list[str], requested: str) -> str | None:
    if requested and requested in method_names:
        return requested
    if "univfd_224" in method_names:
        return "univfd_224"
    matches = [name for name in method_names if "univfd" in name.lower()]
    return matches[0] if len(matches) == 1 else None


def add_gap_metrics(all_metrics: dict[str, dict[str, float]], baseline_name: str | None) -> None:
    if not baseline_name:
        return
    baseline = all_metrics.get(baseline_name)
    if not baseline:
        return
    for method_name, values in all_metrics.items():
        for metric in (
            "ap",
            "gan_ap",
            "dm_ap",
            "accuracy",
            "balanced_accuracy",
            "brier_score",
            "gan_accuracy",
            "dm_accuracy",
            "gan_brier_score",
            "dm_brier_score",
        ):
            if metric in values and metric in baseline:
                gap_name = f"{metric}_gap_vs_univfd"
                values[gap_name] = 0.0 if method_name == baseline_name else values[metric] - baseline[metric]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="twinsynths")
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs/sfld_twinsynths_full"))
    parser.add_argument("--prediction", action="append", default=[])
    parser.add_argument("--baseline-name", default="")
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--split-seed", default="250217105")
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    explicit_predictions = parse_prediction_specs(args.prediction)
    discovered_predictions = discover_predictions(args.pred_dir)
    train_methods, train_prediction_files, train_split_seed = read_train_methods(args.train_scores, args.experiment)
    split_seed = train_split_seed or args.split_seed

    predictions = dict(discovered_predictions)
    predictions.update(train_prediction_files)
    predictions.update(explicit_predictions)
    if train_methods:
        missing = [name for name in train_methods if name not in predictions]
        if missing:
            raise SystemExit(f"missing prediction CSVs for train-scored methods: {', '.join(missing)}")
        predictions = {name: predictions[name] for name in train_methods}
    if not predictions:
        raise SystemExit(f"no *_predictions.csv files found in {args.pred_dir}")

    keep = [m.strip() for m in args.metrics.split(",") if m.strip()]
    all_metrics = {name: source_metrics(path, split_seed) for name, path in predictions.items()}
    baseline_name = infer_baseline_name(list(all_metrics), args.baseline_name)
    add_gap_metrics(all_metrics, baseline_name)
    results = {
        name: {metric: values[metric] for metric in keep if metric in values}
        for name, values in sorted(all_metrics.items())
    }

    scores = {
        "metadata": {
            "slice": SLICE,
            "split_style": "deterministic stratified half split over prediction rows by source and label",
            "split_seed": split_seed,
            "train_scores": str(args.train_scores),
            "prediction_files": {name: str(path) for name, path in sorted(predictions.items())},
        },
        "experiments": {args.experiment: {"results": results}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(scores, indent=2, allow_nan=False)
    args.out.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
