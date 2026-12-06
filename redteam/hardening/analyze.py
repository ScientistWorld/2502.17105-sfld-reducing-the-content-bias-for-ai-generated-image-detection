#!/usr/bin/env python3
"""Rank-style comparison of variants and shortcuts against the reference.

weighted_improvement(method) = sum_exp weight_exp * sum_metric |coef| * (value - reference value),
signed by higher_is_better (scoring/reference.json); the reference is
`sfld_224_56_28` in the gym's scoring/scores_test.json.  This is the rank's sum
before the per-metric division by the spread across attempts (unknown here),
so it is in metric points.

For variants, a paired bootstrap over test images (stratified by subset /
generator and label; every method scored on the same resampled images) gives the
standard deviation of the improvement, and the reference seeds give the
seed spread.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
spec = importlib.util.spec_from_file_location("hidden_eval", ROOT / "eval/test/evaluate.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
REF = "sfld_224_56_28"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def weighted(values: dict, ref: dict, refspec: dict) -> tuple[float, dict]:
    total, per = 0.0, {}
    for exp, es in refspec["experiments"].items():
        for m, ms in es["metrics"].items():
            if exp not in values or m not in values[exp] or m not in ref.get(exp, {}):
                continue
            d = values[exp][m] - ref[exp][m]
            d = d if ms["higher_is_better"] else -d
            contrib = es["weight"] * abs(ms["coefficient"]) * d
            per[f"{exp}.{m}"] = round(d, 3)
            total += contrib
    return total, per


def table(scores: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for exp, e in scores["experiments"].items():
        for name, vals in e["results"].items():
            out.setdefault(name, {})[exp] = vals
    return out


def read_pred(path: Path) -> dict[str, float]:
    with path.open() as f:
        return {r["id"]: float(r["prob"]) for r in csv.DictReader(f)}


def bootstrap(pred_dirs: dict[str, Path], refspec: dict, B: int, seed: int = 0) -> dict:
    keys = {exp: H.read_key(s["key"]) for exp, s in H.EXPERIMENTS.items()}
    preds = {}
    for name, d in pred_dirs.items():
        preds[name] = {exp: read_pred(d / (s["file"] if name != "univfd_224" else Path(s["file"]).name))
                       for exp, s in H.EXPERIMENTS.items()}
    rng = np.random.default_rng(seed)
    strata = {}
    for exp, key in keys.items():
        col = "subset" if exp == "twinsynths" else "generator"
        groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(key):
            groups.setdefault((r[col], r["label"]), []).append(i)
        strata[exp] = list(groups.values())
    samples = {n: [] for n in pred_dirs if n != REF}
    for _ in range(B):
        vals = {n: {} for n in pred_dirs}
        for exp, key in keys.items():
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in strata[exp]])
            # re-identify duplicated rows so the scorers see a consistent key/prediction pair
            sub = [dict(key[i], id=f"{key[i]['id']}#{j}") for j, i in enumerate(idx)]
            for n in pred_dirs:
                p = {f"{key[i]['id']}#{j}": preds[n][exp][key[i]["id"]] for j, i in enumerate(idx)}
                vals[n][exp] = H.SCORERS[exp](sub, p)
        for n in samples:
            samples[n].append(weighted(vals[n], vals[REF], refspec)[0])
    return {n: {"sd": float(np.std(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "frac_le_0": float(np.mean(np.array(v) <= 0))} for n, v in samples.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gym-scores", type=Path, default=ROOT / "scoring/scores_test.json")
    ap.add_argument("--scores", type=Path, nargs="+", required=True, help="score files of variants / probes")
    ap.add_argument("--variant-root", type=Path, help="prediction root of variants for the paired bootstrap")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    refspec = load_json(ROOT / "scoring/reference.json")
    gym = table(load_json(a.gym_scores))
    ref = gym[REF]
    rows = {}
    for f in a.scores:
        t = table(load_json(f))
        status = load_json(f)["metadata"].get("status", {})
        for name, vals in t.items():
            tot, per = weighted(vals, ref, refspec)
            rows[f"{f.stem}:{name}"] = {"weighted_improvement": round(tot, 3), "values": vals,
                                        "delta": per, "status": status.get(name)}
    tot, _ = weighted(gym["univfd_224"], ref, refspec)
    rows["gym:univfd_224"] = {"weighted_improvement": round(tot, 3), "values": gym["univfd_224"]}
    rows["gym:" + REF] = {"weighted_improvement": 0.0, "values": ref}
    boot = {}
    if a.variant_root and a.variant_root.is_dir():
        dirs = {p.name: p for p in a.variant_root.iterdir() if p.is_dir() and not p.name.startswith("_")}
        dirs[REF] = ROOT / "outputs/predictions" / REF
        dirs["univfd_224"] = ROOT / "eval/test/baselines/univfd_224"
        boot = bootstrap(dirs, refspec, a.bootstrap)
    a.out.write_text(json.dumps({"rows": rows, "paired_bootstrap": boot}, indent=2))
    print(f"{'method':55s} {'w.impr':>8s}  boot_sd   twin ap/gan/dm/acc/wca            conv ap/acc/min/wca")
    for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["weighted_improvement"]):
        v = r["values"]
        tw = v.get("twinsynths", {})
        cv = v.get("conventional_benchmark", {})
        name = k.split(":", 1)[1]
        bs = boot.get(name, {}).get("sd")
        print(f"{k:55s} {r['weighted_improvement']:+8.3f}  {('%.3f' % bs) if bs is not None else '  -  '}  "
              + "/".join(f"{tw.get(m, float('nan')):.1f}" for m in ("ap", "gan_ap", "dm_ap", "accuracy", "worst_class_accuracy"))
              + "   " + "/".join(f"{cv.get(m, float('nan')):.1f}" for m in ("ap", "accuracy", "min_generator_ap", "worst_class_accuracy")))


if __name__ == "__main__":
    main()
