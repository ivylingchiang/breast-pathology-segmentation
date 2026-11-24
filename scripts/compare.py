"""Print a Markdown table that compares runs on one split.

Usage:
    python scripts/compare.py b1_unet_r34 b2_deeplabv3plus_r34 b3_segformer_mitb2 --split validation
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Other", "Invasive", "In situ", "Normal gland"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    cols = ["Run", "Epoch", "mIoU", "mDice", "Pixel acc"] + [f"IoU {n}" for n in NAMES]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|")
    for run in args.runs:
        path = ROOT / "outputs" / run / f"metrics_{args.split}.json"
        if not path.exists():
            print(f"| {run} | (missing {path.name}) |")
            continue
        m = json.loads(path.read_text())
        vals = [m["epoch"], m["mIoU"], m["mDice"], m["pixel_acc"]] + [m[f"IoU_{c}"] for c in range(4)]
        cells = [str(vals[0])] + [f"{v:.4f}" for v in vals[1:]]
        print(f"| {run} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
