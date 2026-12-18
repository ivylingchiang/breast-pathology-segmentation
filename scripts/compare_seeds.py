"""Compare experiment groups over seeds on Validation.

Runs named <group>_sd<seed> (as scripts/run_b2.sh names them) form one group.
For each group the table shows the mean (and std, with 2 or more seeds) of the
best-epoch mIoU and the stable mIoU (mean over the last 20% of epochs, less
optimistic than the best epoch), the stable-mIoU difference to a reference
group, and the mean stable IoU per class.

Usage:
    python scripts/compare_seeds.py b2_ [--ref b2_base] [--root outputs]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Other", "Invasive", "In situ", "Normal gland"]


def fmt(vals):
    if len(vals) < 2:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", nargs="?", default="", help="only runs whose name starts with this")
    parser.add_argument("--ref", help="reference group for the difference column")
    parser.add_argument("--root", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    groups = defaultdict(list)
    for p in sorted(Path(args.root).glob(f"{args.prefix}*/summary.json")):
        s = json.loads(p.read_text())
        if s.get("smoke"):
            continue
        m = re.fullmatch(r"(.+)_sd(\d+)", s["name"])
        groups[m.group(1) if m else s["name"]].append(s)
    if not groups:
        print(f"no finished runs matching {args.prefix}* in {args.root}")
        return

    ref = None
    if args.ref:
        if args.ref in groups:
            ref = np.mean([s["stable_mIoU"] for s in groups[args.ref]])
        else:
            print(f"(reference group {args.ref} has no finished runs)")

    cols = ["Group", "Seeds", "Best mIoU", "Stable mIoU", "Δ stable"] + [f"IoU {n}" for n in NAMES]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|")
    for name, runs in sorted(groups.items(), key=lambda kv: (kv[0] != args.ref, kv[0])):
        stable = [s["stable_mIoU"] for s in runs]
        delta = "" if ref is None or name == args.ref else f"{np.mean(stable) - ref:+.4f}"
        per_class = [f"{np.mean([s[f'stable_IoU_{c}'] for s in runs]):.4f}" for c in range(4)]
        cells = [name, str(len(runs)), fmt([s["best_mIoU"] for s in runs]), fmt(stable), delta] + per_class
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
