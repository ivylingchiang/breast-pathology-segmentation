"""Predict one split with a trained model, score it, and optionally save outputs.

Usage:
    python scripts/predict.py --run t3_cnx_full_sd42 --split validation --mode tta --save-probs
    python scripts/predict.py --weights weights/b1_unet_r34/best.pt --split validation

Modes: plain | tta | slide | tta_slide | sNN | tta_sNN (slide and the wider view sNN, e.g. s75,
need ALLOW_ROI_CONTEXT=1; see src/infer.py).

Writes (in outputs/<name>/):
    metrics_<split>_<mode>.json   overall, per-source and patient-bootstrap metrics
    probs_<split>_<mode>.npy      uint8 probabilities, (N, 4, 512, 512)   [--save-probs]
    pred_<split>_<mode>/<id>.png  512x512 single-channel PNG               [--save-png]
        Valid pixels hold 0/1/2/3; pixels outside the provided valid mask are 255.

Test is protected: --split test needs --final. Run it once per model on the fixed Test list
(the final model and the control; docs/evaluation.md, Section 5.5).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.infer import load_checkpoint, load_masks, per_patch_cm, predict_split, report, write_pngs  # noqa: E402
from src.metrics import format_metrics  # noqa: E402
from train import pick_device  # noqa: E402


def mode_arg(mode):
    if mode in ("plain", "tta", "slide", "tta_slide", "slide512", "slide512ms") or re.fullmatch(r"(tta_)?s[1-9][0-9]", mode):
        return mode
    raise argparse.ArgumentTypeError(f"unknown mode {mode!r}")


def guard_test(split, final):
    if split == "test" and not final:
        sys.exit("Refusing to touch Test without --final. Test is for the single final evaluation only.")


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run name; loads weights/<run>/<--ckpt>.pt")
    src.add_argument("--weights")
    parser.add_argument("--ckpt", default="best", choices=["best", "final"], help="with --run: which weights")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--mode", default="plain", type=mode_arg,
                        help="plain | tta | slide | tta_slide | sNN | tta_sNN (wider view at scale NN/100) | "
                             "slide512 | slide512ms (512 px windows with TTA, + a 0.75-scale pass; ens_w7)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--save-png", action="store_true")
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument("--out-root", default=str(ROOT / "outputs"), help="outputs root (smoke tests use outputs/_smoke)")
    parser.add_argument("--limit", type=int, help="smoke test: predict only about the first N patches")
    args = parser.parse_args()
    guard_test(args.split, args.final)

    weights = Path(args.weights) if args.weights else ROOT / "weights" / args.run / f"{args.ckpt}.pt"
    device = pick_device()
    model, cfg = load_checkpoint(weights, device)
    name = cfg["name"]
    data_root = ROOT / cfg["data_root"]
    out_dir = Path(args.out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    probs = predict_split(model, cfg, args.split, device, args.mode, args.batch_size, limit=args.limit)
    pred = probs.argmax(1).astype(np.uint8)
    masks, _ = load_masks(data_root, args.split)
    cms = per_patch_cm(pred, masks)
    res = report(cms, data_root, args.split)
    res.update({"model": name, "split": args.split, "mode": args.mode, "weights": str(weights)})
    (out_dir / f"metrics_{args.split}_{args.mode}.json").write_text(json.dumps(res, indent=2))
    if args.save_probs:
        np.save(out_dir / f"probs_{args.split}_{args.mode}.npy", probs)
    if args.save_png:
        write_pngs(pred, data_root, args.split, out_dir / f"pred_{args.split}_{args.mode}")
    ci = res["bootstrap_95ci"]["mIoU"]
    print(f"[{name}] {args.split}/{args.mode}: {format_metrics(res)}  (mIoU 95% CI {ci[0]:.3f}-{ci[1]:.3f})")


if __name__ == "__main__":
    main()
