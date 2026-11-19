"""Aggregate evaluate.py outputs: macro average over scenes per seed, then mean and population SD over seeds.

    python -m evisplat.inference.aggregate --root outputs/lerf_ovs            # finds <scene>/eval/seed*.json
    python -m evisplat.inference.aggregate --evals a.json b.json --out summary.json

mIoU is the mean IoU over (frame, label) pairs of a scene; mAcc@0.25 is the fraction of those pairs with IoU > 0.25.
The seed of a file is parsed from its name (``seed<seed>.json``) unless the parent directory is named ``<seed>``.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = ("mIoU", "mAcc@0.25")


def scene_metrics(result):
    """mIoU and mAcc@0.25 (in %) of one evaluate.py result."""
    rows = result["rows"]
    return {"mIoU": 100 * sum(r["iou"] for r in rows) / len(rows),
            "mAcc@0.25": 100 * sum(r["iou"] > 0.25 for r in rows) / len(rows),
            "n_query_frames": len(rows)}


def seed_of(path):
    """Seed label of an evaluation file (``seed<seed>.json`` or its parent directory name)."""
    match = re.fullmatch(r"seed(.+)\.json", path.name)
    return match.group(1) if match else path.parent.name


def aggregate(paths):
    """Per-seed scene macro averages, scene means, and mean / population SD over seeds."""
    table = defaultdict(dict)
    for path in paths:
        result = json.loads(path.read_text())
        table[seed_of(path)][result["scene"]] = scene_metrics(result)
    scenes = sorted({s for per_seed in table.values() for s in per_seed})
    for seed, per_seed in table.items():
        missing = set(scenes) - set(per_seed)
        if missing:
            raise ValueError(f"seed {seed} lacks scenes {sorted(missing)}")
    seed_macro = {seed: {m: statistics.mean(per_seed[s][m] for s in scenes) for m in METRICS}
                  for seed, per_seed in sorted(table.items())}
    summary = {
        "scenes": scenes,
        "per_seed_scene": {seed: dict(sorted(v.items())) for seed, v in sorted(table.items())},
        "seed_macro": seed_macro,
        "scene_means": {s: {m: statistics.mean(table[seed][s][m] for seed in table) for m in METRICS} for s in scenes},
        "overall": {m: statistics.mean(v[m] for v in seed_macro.values()) for m in METRICS},
        "population_sd": {m: statistics.pstdev(v[m] for v in seed_macro.values()) for m in METRICS},
        "total_query_frames": sum(v["n_query_frames"] for per_seed in table.values() for v in per_seed.values()),
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", type=Path, help="dataset output directory with <scene>/eval/seed*.json")
    src.add_argument("--evals", type=Path, nargs="+", help="explicit evaluation JSON files")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    paths = sorted(args.root.glob("*/eval/seed*.json")) if args.root else args.evals
    if not paths:
        raise FileNotFoundError("no evaluation files found")
    summary = aggregate(paths)
    for seed, v in summary["seed_macro"].items():
        print(f"seed {seed}: " + "  ".join(f"{m} {v[m]:.2f}" for m in METRICS))
    print("overall: " + "  ".join(f"{m} {summary['overall'][m]:.2f} +- {summary['population_sd'][m]:.2f}"
                                  for m in METRICS))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
