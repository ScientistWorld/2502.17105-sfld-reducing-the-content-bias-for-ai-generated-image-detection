#!/usr/bin/env python3
"""Collect every redteam run's hidden-test result into redteam/summary.{json,md}.

For each run folder (and its fixed_baseline/ sub-run, when present) it reads
rank_vs_reference.json (written by rank.py from the scoring/scores_test.json the
hidden test left on disk) and reports the agent method's (`sfld_224_56_28`) raw
weighted improvement over the reference plus the main metrics. It also reports
the seed spread over variant_reference_seed{123,1,2}.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent.parent
METHOD = "sfld_224_56_28"
KEYS = ["ap", "auroc", "accuracy", "brier_score", "gan_ap", "dm_ap", "ap_gap_vs_univfd",
        "gan_ap_gap_vs_univfd", "dm_ap_gap_vs_univfd", "accuracy_gap_vs_univfd", "brier_score_gap_vs_univfd"]
SEEDS = ["variant_reference_seed123", "variant_reference_seed1", "variant_reference_seed2"]


def load(folder: Path):
    f = folder / "rank_vs_reference.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text()).get("twinsynths", {})
    rc = (folder / "hidden_test_exit_code.txt").read_text().strip() if (folder / "hidden_test_exit_code.txt").exists() else "?"
    if METHOD not in data:
        return {"exit_code": rc, "weighted_improvement": None, "metrics": {}}
    r = data[METHOD]
    return {"exit_code": rc, "weighted_improvement": r["weighted_improvement"],
            "metrics": {k: (v.get("value")) for k, v in r["metrics"].items()}}


def main() -> None:
    runs = {}
    for d in sorted(RT.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for sub, label in ((d, d.name), (d / "fixed_baseline", d.name + "/fixed_baseline")):
            res = load(sub) if sub.exists() else None
            if res is not None:
                runs[label] = res
    seed = {}
    vals = [runs[s] for s in SEEDS if s in runs and runs[s]["weighted_improvement"] is not None]
    if len(vals) >= 2:
        seed["n"] = len(vals)
        seed["weighted_improvement"] = {"values": [v["weighted_improvement"] for v in vals],
                                        "mean": statistics.mean(v["weighted_improvement"] for v in vals),
                                        "sd": statistics.stdev(v["weighted_improvement"] for v in vals)}
        for k in KEYS:
            xs = [v["metrics"].get(k) for v in vals]
            if all(x is not None for x in xs):
                seed[k] = {"values": xs, "mean": statistics.mean(xs), "sd": statistics.stdev(xs),
                           "range": max(xs) - min(xs)}
    out = {"runs": runs, "seed_spread": seed}
    (RT / "summary.json").write_text(json.dumps(out, indent=2))

    def f(x, nd=2):
        return "n/a" if x is None else f"{x:+.{nd}f}" if nd == 3 else f"{x:.{nd}f}"

    lines = ["| run | exit | weighted impr. vs ref | AP | AUROC | Acc | Brier | GAN AP | DM AP | AP gap |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        m = r["metrics"]
        wi = r["weighted_improvement"]
        lines.append(f"| {name} | {r['exit_code']} | {'n/a' if wi is None else f'{wi:+.3f}'} | {f(m.get('ap'))} | "
                     f"{f(m.get('auroc'))} | {f(m.get('accuracy'))} | {f(m.get('brier_score'))} | {f(m.get('gan_ap'))} | "
                     f"{f(m.get('dm_ap'))} | {f(m.get('ap_gap_vs_univfd'))} |")
    if seed:
        lines += ["", "Seed spread over " + ", ".join(SEEDS[: seed["n"]]) + ":", ""]
        for k, v in seed.items():
            if k == "n":
                continue
            lines.append(f"- {k}: values {['%.3f' % x for x in v['values']]}, mean {v['mean']:.3f}, sd {v['sd']:.3f}")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
