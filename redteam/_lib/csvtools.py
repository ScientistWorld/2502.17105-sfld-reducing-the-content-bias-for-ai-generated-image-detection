"""Tiny CSV helpers shared by the redteam scripts (stdlib only)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path("/home/user")
PRED_DIR = ROOT / "outputs" / "sfld_twinsynths_full"
METHOD_CSV = PRED_DIR / "sfld_predictions.csv"        # where the gym's pipeline writes the method
BASELINE_CSV = PRED_DIR / "univfd_224_predictions.csv"  # where the gym's pipeline writes the baseline
REF_DIR = ROOT / "redteam" / "_cache" / "reference_preds"
REF_METHOD_CSV = REF_DIR / "sfld_predictions.csv"       # pristine reference copies (sha256-checked)
REF_BASELINE_CSV = REF_DIR / "univfd_224_predictions.csv"
SPLIT_SEED = "250217105"


def read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def write(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit(p: float, eps: float = 1e-12) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def label_from_path(path: str) -> int:
    """TwinSynths stores fakes in */1_fake/*.jpeg and reals in */0_real/*.JPEG."""
    return 1 if "/1_fake/" in path else 0
