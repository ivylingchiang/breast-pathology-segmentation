"""Export same-name class-index PNGs and optionally reconstruct complete ROIs."""
import argparse
import csv
import hashlib
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import amp_dtype, manifest, manifest_hashes, project_path, runtime_device, write_json
from .data import make_dataset
from .metrics import confusion_matrix, summarize
from .models import build_model
from .train import autocast
from .visualize import save_comparison


def stitch_roi(width, height, patches):
    prediction = np.full((height, width), 255, dtype=np.uint8)
    covered = np.zeros((height, width), dtype=bool)
    for row, patch in patches:
        x, y, w, h = (int(row[key]) for key in ["x", "y", "crop_width", "crop_height"])
        if patch.shape != (512, 512):
            raise ValueError(f"Invalid patch shape: {patch.shape}")
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError("Patch coordinates extend beyond ROI")
        if covered[y:y+h, x:x+w].any():
            raise ValueError("Unexpected overlapping patches")
        prediction[y:y+h, x:x+w] = patch[:h, :w]
        covered[y:y+h, x:x+w] = True
    return prediction, covered


def reconstruct(root, split, output, patch_confusion):
    _, patches = manifest(root, split=split)
    roi_base, rois = manifest(root, kind="roi", split=split)
    grouped = defaultdict(list)
    for row in patches:
        grouped[row["roi_id"]].append(row)
    combined = torch.zeros((4, 4), dtype=torch.int64)
    roi_scores = []
    for row in tqdm(rois, desc="reconstruct ROIs"):
        def pieces():
            for patch in grouped[row["roi_id"]]:
                with Image.open(output / "patches" / f"{patch['patch_id']}.png") as source:
                    yield patch, np.array(source)
        pred, covered = stitch_roi(int(row["width"]), int(row["height"]), pieces())
        with Image.open(roi_base / row["mask_path"]) as source:
            truth = np.array(source, dtype=np.int64)
        with Image.open(roi_base / row["valid_mask_path"]) as source:
            valid = np.array(source) == 1
        truth[~valid] = 255
        valid = truth != 255
        if not covered[valid].all() or not np.isin(pred[valid], [0, 1, 2, 3]).all():
            raise RuntimeError(f"Missing valid ROI predictions: {row['roi_id']}")
        pred[~valid] = 255
        cm = confusion_matrix(torch.from_numpy(pred.astype(np.int64)), torch.from_numpy(truth))
        combined += cm
        metrics = summarize(cm.numpy())
        roi_scores.append({"roi_id": row["roi_id"], "patient_id": row["patient_id"], "miou": metrics["miou"], "macro_dice": metrics["macro_dice"]})
        (output / "rois").mkdir(exist_ok=True)
        Image.fromarray(pred).save(output / "rois" / f"{row['roi_id']}.png")
    if not torch.equal(combined, patch_confusion):
        raise RuntimeError("ROI and patch confusion matrices differ; check reconstruction/data alignment")
    write_json(output / "roi_metrics.json", roi_scores)
    with (output / "roi_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["roi_id", "patient_id", "miou", "macro_dice"])
        writer.writeheader(); writer.writerows(roi_scores)
    ranked = sorted([r for r in roi_scores if r["miou"] is not None], key=lambda r: r["miou"])
    selected = {r["roi_id"] for r in ranked[:3] + ranked[-3:]}
    lookup = {r["roi_id"]: r for r in roi_scores}
    for row in rois:
        if row["roi_id"] not in selected:
            continue
        with Image.open(roi_base / row["image_path"]) as source:
            image = source.convert("RGB")
        with Image.open(roi_base / row["mask_path"]) as source:
            truth = np.array(source)
        with Image.open(output / "rois" / f"{row['roi_id']}.png") as source:
            pred = np.array(source)
        save_comparison(image, truth, pred, output / "previews" / f"{row['roi_id']}.png", f"{row['roi_id']} | {split} | mIoU={lookup[row['roi_id']]['miou']:.4f}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="Acknowledge that Test is a final evaluation of a frozen model")
    parser.add_argument("--reconstruct", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--offload-members", action="store_true", help="Fusion only: keep inactive expert weights on CPU to reduce GPU memory")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size >= 1 and workers >= 0 are required")
    if args.split == "test" and not args.final:
        parser.error("Use Test only after freezing the model/configuration; then pass --final.")
    path = project_path(args.checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload["config"]
    if args.offload_members and config.get("architecture") != "class_probability_fusion":
        parser.error("--offload-members is supported only by class_probability_fusion")
    if config.get("overfit"):
        parser.error("A diagnostic overfit checkpoint is not an official evaluation model")
    if payload["manifest_hashes"] != manifest_hashes(config["data_root"]):
        raise RuntimeError("Checkpoint and current dataset manifests differ")
    output = project_path(args.output) if args.output else path.parent / "evaluation" / args.split
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a fresh --output.")
    device = runtime_device(args.device)
    torch.set_num_threads(8)
    model = build_model(config, pretrained=False)
    model.load_state_dict(payload["model"]); model.eval()
    if config.get("architecture") == "class_probability_fusion":
        model.prepare_for_inference(device, offload_members=args.offload_members)
    else:
        model.to(device)
    dataset = make_dataset(config, args.split, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    dtype = amp_dtype(device, config["amp"])
    cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
    (output / "patches").mkdir(parents=True)
    write_json(output / "status.json", {"state": "evaluating", "split": args.split})
    for image, target, ids in tqdm(loader, desc=f"predict {args.split}"):
        image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
        with autocast(device, dtype):
            logits = model(image)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite inference logits; refusing to export invalid predictions")
        pred = logits.argmax(1)
        cm += confusion_matrix(pred, target)
        pred = pred.masked_fill(target == 255, 255).byte().cpu().numpy()
        for pid, array in zip(ids, pred):
            Image.fromarray(array).save(output / "patches" / f"{pid}.png")
    cm = cm.cpu()
    metrics = summarize(cm.numpy())
    with path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metrics.update(split=args.split, checkpoint=str(path), epoch=payload["epoch"], checkpoint_sha256=checkpoint_hash)
    write_json(output / "metrics.json", metrics)
    if args.reconstruct:
        reconstruct(config["data_root"], args.split, output, cm)
    write_json(output / "status.json", {"state": "complete", "split": args.split, "miou": metrics["miou"]})
    print(f"{args.split} mIoU={metrics['miou']:.4f}; outputs: {output}")


if __name__ == "__main__":
    main()
