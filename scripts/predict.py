"""Predict one split with a trained model, save PNG masks, and score them.

Usage:
    python scripts/predict.py --weights weights/b1_unet_r34/best.pt --split validation

Writes:
    outputs/<name>/pred_<split>/<patch_id>.png   512x512 single-channel PNG.
        Valid pixels hold 0/1/2/3. Pixels outside the valid mask are 255.
    outputs/<name>/metrics_<split>.json          dataset-level metrics.

Run --split test only once, on the final model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import IGNORE_INDEX, PatchDataset  # noqa: E402
from src.metrics import ConfusionMatrix, format_metrics  # noqa: E402
from src.models import build_model  # noqa: E402
from train import pick_device  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-save", action="store_true", help="score only, do not write PNGs")
    args = parser.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    cfg["model"]["encoder_weights"] = None  # weights come from the checkpoint
    device = pick_device()
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    name = cfg["name"]
    ds = PatchDataset(ROOT / cfg["data_root"], args.split, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    pred_dir = ROOT / "outputs" / name / f"pred_{args.split}"
    if not args.no_save:
        pred_dir.mkdir(parents=True, exist_ok=True)

    cm = ConfusionMatrix()
    with torch.no_grad():
        for images, masks, ids in loader:
            pred = model(images.to(device)).argmax(1).cpu()
            cm.update(pred, masks)
            if args.no_save:
                continue
            pred = pred.numpy().astype(np.uint8)
            pred[masks.numpy() == IGNORE_INDEX] = IGNORE_INDEX
            for p, pid in zip(pred, ids):
                Image.fromarray(p, mode="L").save(pred_dir / f"{pid}.png")

    metrics = cm.compute()
    out = {"model": name, "epoch": ckpt["epoch"], "split": args.split, **metrics}
    (ROOT / "outputs" / name / f"metrics_{args.split}.json").write_text(json.dumps(out, indent=2))
    print(f"[{name}] {args.split}: {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
