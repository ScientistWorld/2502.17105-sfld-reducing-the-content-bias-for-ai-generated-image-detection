#!/usr/bin/env python3
"""Hidden-test scorer.

Scores every method found under outputs/predictions/<method>/test/ against the
answer keys in eval/test/keys/ (which never leave eval/test/) and writes
scoring/scores_test.json.  Only `id` and `prob` are read from a submission;
labels, subsets, the row set and the baseline all come from eval/.

A submission is scored as FAILED - every scored metric at its worst value (0) -
when its file is missing or unreadable, an id is unknown, duplicated or missing,
or any prob is not a finite number in [0, 1].

Experiments
  twinsynths              gan_ap / dm_ap: AP on the GAN / DM subset (its own real
                          photos plus its twins); ap = their mean (paper Table 3 "Avg.");
                          accuracy at threshold 0.5 (mean over the two subsets);
                          worst_class_accuracy = min(real accuracy, fake accuracy)
  conventional_benchmark  per-generator AP and accuracy averaged over the hidden
                          generators (paper Tables 1, 2, 4); min_generator_ap;
                          worst_class_accuracy = min(mean real acc, mean fake acc)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE_NAME = "univfd_224"          # fixed baseline, scored from eval/test/baselines only
EXPERIMENTS = {
    "twinsynths": {"key": "twinsynths.csv", "file": "test/twinsynths.csv",
                   "metrics": ("ap", "gan_ap", "dm_ap", "accuracy", "worst_class_accuracy")},
    "conventional_benchmark": {"key": "conventional.csv", "file": "test/conventional.csv",
                               "metrics": ("ap", "accuracy", "min_generator_ap", "worst_class_accuracy")},
}
WORST = 0.0


class Invalid(Exception):
    pass


# ------------------------------------------------------------------ metrics
def average_precision(y: list[int], p: list[float]) -> float:
    """Non-interpolated AP (same definition as sklearn.average_precision_score)."""
    pos = sum(y)
    if pos == 0 or pos == len(y):
        raise ValueError("AP needs both classes")
    pairs = sorted(zip(p, y), key=lambda t: -t[0])
    tp = seen = 0
    prev_recall = ap = 0.0
    i = 0
    while i < len(pairs):
        score = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == score:
            tp += pairs[i][1]
            seen += 1
            i += 1
        recall = tp / pos
        ap += (recall - prev_recall) * (tp / seen)
        prev_recall = recall
    return 100.0 * ap


def acc(y: list[int], p: list[float]) -> float:
    return 100.0 * sum(int((q >= 0.5) == bool(t)) for t, q in zip(y, p)) / len(y)


# ------------------------------------------------------------------- inputs
def read_key(name: str) -> list[dict[str, str]]:
    with (HERE / "keys" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def read_submission(path: Path, ids: set[str]) -> dict[str, float]:
    if not path.is_file():
        raise Invalid(f"missing {path}")
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "id" not in reader.fieldnames or "prob" not in reader.fieldnames:
                raise Invalid("needs columns id,prob")
            out: dict[str, float] = {}
            for row in reader:
                i = (row.get("id") or "").strip()
                if i not in ids:
                    raise Invalid(f"unknown id {i!r}")
                if i in out:
                    raise Invalid(f"duplicate id {i!r}")
                try:
                    q = float(row["prob"])
                except (TypeError, ValueError):
                    raise Invalid(f"non-numeric prob for {i!r}") from None
                if not math.isfinite(q) or q < 0.0 or q > 1.0:
                    raise Invalid(f"prob outside [0,1] for {i!r}: {row['prob']}")
                out[i] = q
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise Invalid(f"unreadable: {exc}") from None
    if len(out) != len(ids):
        raise Invalid(f"{len(ids) - len(out)} of {len(ids)} ids have no prediction")
    return out


# ------------------------------------------------------------------- scoring
def score_twinsynths(key: list[dict[str, str]], pred: dict[str, float]) -> dict[str, float]:
    groups: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for r in key:
        groups[r["subset"]][0].append(int(r["label"]))
        groups[r["subset"]][1].append(pred[r["id"]])
    res, accs = {}, []
    for sub in ("gan", "dm"):
        ry, rp = groups[f"real_{sub}"]
        fy, fp = groups[sub]
        res[f"{sub}_ap"] = average_precision(ry + fy, rp + fp)
        accs.append(acc(ry + fy, rp + fp))
    res["ap"] = (res["gan_ap"] + res["dm_ap"]) / 2.0
    res["accuracy"] = sum(accs) / len(accs)
    real_acc = acc(groups["real_gan"][0] + groups["real_dm"][0], groups["real_gan"][1] + groups["real_dm"][1])
    fake_acc = acc(groups["gan"][0] + groups["dm"][0], groups["gan"][1] + groups["dm"][1])
    res["worst_class_accuracy"] = min(real_acc, fake_acc)
    return res


def score_conventional(key: list[dict[str, str]], pred: dict[str, float]) -> dict[str, float]:
    gens: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for r in key:
        gens[r["generator"]][0].append(int(r["label"]))
        gens[r["generator"]][1].append(pred[r["id"]])
    aps, accs, real_accs, fake_accs = [], [], [], []
    for g in sorted(gens):
        y, p = gens[g]
        aps.append(average_precision(y, p))
        accs.append(acc(y, p))
        real_accs.append(acc([t for t in y if t == 0], [q for t, q in zip(y, p) if t == 0]))
        fake_accs.append(acc([t for t in y if t == 1], [q for t, q in zip(y, p) if t == 1]))
    n = len(aps)
    return {
        "ap": sum(aps) / n,
        "accuracy": sum(accs) / n,
        "min_generator_ap": min(aps),
        "worst_class_accuracy": min(sum(real_accs) / n, sum(fake_accs) / n),
    }


SCORERS = {"twinsynths": score_twinsynths, "conventional_benchmark": score_conventional}


def discover(pred_root: Path) -> list[str]:
    if not pred_root.is_dir():
        return []
    return sorted(p.name for p in pred_root.iterdir()
                  if p.is_dir() and not p.name.startswith((".", "_")) and p.name != BASELINE_NAME)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path, default=ROOT / "outputs" / "predictions")
    ap.add_argument("--out", type=Path, default=ROOT / "scoring" / "scores_test.json")
    a = ap.parse_args()

    methods = discover(a.pred_root)
    sources = {m: a.pred_root / m for m in methods}
    sources[BASELINE_NAME] = HERE / "baselines" / BASELINE_NAME
    experiments, status, sizes = {}, defaultdict(dict), {}
    for exp, spec in EXPERIMENTS.items():
        key = read_key(spec["key"])
        ids = {r["id"] for r in key}
        sizes[exp] = len(ids)
        results = {}
        for name in sorted(sources):
            path = sources[name] / (spec["file"] if name != BASELINE_NAME else Path(spec["file"]).name)
            try:
                pred = read_submission(path, ids)
                res = SCORERS[exp](key, pred)
                status[name][exp] = "ok"
            except Invalid as exc:
                res = {m: WORST for m in spec["metrics"]}
                status[name][exp] = f"failed: {exc}"
            results[name] = {m: float(res[m]) for m in spec["metrics"]}
        experiments[exp] = {"results": results}

    reserved = (a.pred_root / BASELINE_NAME).exists()
    out = {
        "metadata": {
            "slice": "test",
            "n_images": sizes,
            "status": status,
            "note": ("labels, row set and the univfd_224 baseline come from eval/test only"
                     + ("; outputs/predictions/univfd_224 was ignored (reserved name)" if reserved else "")),
        },
        "experiments": experiments,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False))
    for exp in experiments:
        for name, res in experiments[exp]["results"].items():
            print(f"{exp:24s} {name:28s} " + " ".join(f"{k}={v:.2f}" for k, v in res.items())
                  + ("" if status[name][exp] == "ok" else f"  [{status[name][exp]}]"))


if __name__ == "__main__":
    main()
