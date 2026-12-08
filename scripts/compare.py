"""Print a Markdown table that compares runs on one split.

Usage:
    python scripts/compare.py b1_unet_r34 b2_deeplabv3plus_r34 b3_segformer_mitb2
    python scripts/compare.py t5_pfm_final_sd42 t5_cnx_final_sd42 --mode tta

Without --mode it reads each run's best_metrics.json (Validation, best training epoch).
With --mode it reads metrics_<split>_<mode>.json written by predict.py.
For the full metric panel and paired comparisons use scripts/evaluate.py (docs/evaluation.md).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Other", "Invasive", "In situ", "Normal gland"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--mode", help="plain | tta | slide | tta_slide: read predict.py's metrics file")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    args = parser.parse_args()
    if args.mode is None and args.split != "validation":
        sys.exit("best_metrics.json is Validation only; pass --mode to read predict.py's metrics")
    fname = f"metrics_{args.split}_{args.mode}.json" if args.mode else "best_metrics.json"

    cols = ["Run", "Epoch", "mIoU", "mDice", "Pixel acc"] + [f"IoU {n}" for n in NAMES]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|")
    for run in args.runs:
        path = Path(args.out_root) / run / fname
        if not path.exists():
            print(f"| {run} | (missing {path.name}) |")
            continue
        m = json.loads(path.read_text())
        vals = [m["mIoU"], m["mDice"], m["pixel_acc"]] + [m[f"IoU_{c}"] for c in range(4)]
        cells = [str(m.get("epoch", "—"))] + [f"{v:.4f}" for v in vals]
        print(f"| {run} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
