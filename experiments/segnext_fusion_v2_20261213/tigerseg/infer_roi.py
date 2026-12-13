"""Unified inference & case-analysis tool: plain, D4-TTA, Gaussian sliding-window, and tta_slide.

Computes split-level pooled mIoU, per-source (TCGA/RUMC/JB) mIoU, per-ROI metrics,
exports course-format 512x512 uint8 patch PNGs & stitched ROI PNGs, generates
side-by-side previews for worst ROIs, and optionally saves FP16 probability caches.
"""
import argparse
import csv
import hashlib
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from .analyze_cases import describe, matrix
from .common import CLASS_NAMES, amp_dtype, manifest, manifest_hashes, project_path, runtime_device, write_json
from .data import make_dataset
from .models import build_model
from .objectives import primary_logits
from .train import autocast
from .visualize import save_comparison


def _gaussian_weight(size=512, device="cpu"):
    ax = torch.linspace(-1.0, 1.0, size, device=device)
    g = torch.exp(-(ax ** 2) / (2.0 * 0.5 ** 2))
    return (g[:, None] * g[None, :]).clamp(min=1e-3)


@torch.inference_mode()
def forward_probs(model, x, dtype, tta=False):
    if not tta:
        with autocast(x.device, dtype):
            return primary_logits(model(x)).float().softmax(1)
    acc = None
    for flip in (False, True):
        xf = x.flip(3) if flip else x
        for k in range(4):
            xk = torch.rot90(xf, k, (2, 3))
            with autocast(x.device, dtype):
                p = primary_logits(model(xk)).float().softmax(1)
            p = torch.rot90(p, -k, (2, 3))
            if flip:
                p = p.flip(3)
            acc = p if acc is None else acc + p
    return acc / 8.0


def _sliding_starts(length, window=512, stride=256):
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] + window < length:
        starts.append(length - window)
    return starts


def _extract_context_crop(roi_rgb, x, y, context_scale, size=512):
    extent = size * context_scale
    left = x - (extent - size) // 2
    top = y - (extent - size) // 2
    canvas = Image.new("RGB", (extent, extent), "white")
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(roi_rgb.width, left + extent), min(roi_rgb.height, top + extent)
    if x1 > x0 and y1 > y0:
        canvas.paste(roi_rgb.crop((x0, y0, x1, y1)), (x0 - left, y0 - top))
    return canvas.resize((size, size), Image.Resampling.BILINEAR)


def _tensor_from_rgb(pil_img, mean, std):
    t = torch.from_numpy(np.array(pil_img)).permute(2, 0, 1).float().div_(255.0)
    return (t - mean) / std


def _summarize_cm_dict(cm_np):
    d = describe(cm_np)
    for c, name in enumerate(CLASS_NAMES):
        tp = float(cm_np[c, c])
        pred_c = float(cm_np[:, c].sum())
        true_c = float(cm_np[c, :].sum())
        d["per_class"][name]["precision"] = float(tp / pred_c) if pred_c > 0 else None
        d["per_class"][name]["recall"] = float(tp / true_c) if true_c > 0 else None
    return d


@torch.inference_mode()
def run_inference(
    checkpoint_path,
    split,
    mode="tta",
    output_dir=None,
    batch_size=4,
    workers=2,
    device_name="cuda",
    stride=256,
    save_probs=False,
    reconstruct=True,
    final=False,
    offload_members=False,
    max_previews=10,
    scales=(1.0,),
):
    if split == "test" and not final:
        raise ValueError("Test evaluation requires final=True after freezing the model.")
    scales = tuple(float(s) for s in scales)
    if not scales or any(s <= 0 for s in scales):
        raise ValueError("scales must be positive floats")
    path = project_path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    config["context_cache_rois"] = 16
    if config.get("overfit"):
        raise ValueError("Diagnostic overfit checkpoint cannot be evaluated officially")
    if payload["manifest_hashes"] != manifest_hashes(config["data_root"]):
        raise RuntimeError("Checkpoint and dataset manifests differ")

    output = project_path(output_dir) if output_dir else path.parent / "evaluation" / f"{split}_{mode}"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    device = runtime_device(device_name)
    dtype = amp_dtype(device, config["amp"])
    model = build_model(config, pretrained=False)
    model.load_state_dict(payload["model"])
    model.eval()
    if config.get("architecture") == "class_probability_fusion":
        model.prepare_for_inference(device, offload_members=offload_members)
    else:
        model.to(device)

    use_tta = "tta" in mode
    use_slide = "slide" in mode
    context_scale = config.get("context_scale", 1)

    patch_base, patch_rows = manifest(config["data_root"], kind="patch", split=split)
    roi_base, roi_rows = manifest(config["data_root"], kind="roi", split=split)
    grouped_patches = defaultdict(list)
    for prow in patch_rows:
        grouped_patches[prow["roi_id"]].append(prow)

    (output / "patches").mkdir(parents=True)
    if reconstruct:
        (output / "rois").mkdir(parents=True)
        (output / "previews").mkdir(parents=True)

    t_start = time.perf_counter()
    patch_probs_map = {} if save_probs else None
    total_cm = np.zeros((4, 4), dtype=np.int64)
    source_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    roi_records = []

    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    if not use_slide:
        ds = make_dataset(config, split, augment=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                            pin_memory=(device.type == "cuda"))
        patch_preds = {}
        for images, targets, ids in tqdm(loader, desc=f"infer {split} [{mode}]"):
            images = images.to(device, non_blocking=True)
            probs = forward_probs(model, images, dtype, tta=use_tta).cpu()
            preds = probs.argmax(1).numpy().astype(np.uint8)
            t_np = targets.numpy()
            for idx, pid in enumerate(ids):
                arr = preds[idx]
                arr[t_np[idx] == 255] = 255
                patch_preds[pid] = arr
                Image.fromarray(arr).save(output / "patches" / f"{pid}.png")
                if save_probs:
                    patch_probs_map[pid] = probs[idx].half().numpy()
        # Stitch ROIs & compute per-ROI/source/total metrics
        for rrow in tqdm(roi_rows, desc="stitch & score ROIs"):
            rid = rrow["roi_id"]
            w, h = int(rrow["width"]), int(rrow["height"])
            pred_roi = np.full((h, w), 255, dtype=np.uint8)
            for prow in grouped_patches[rid]:
                x, y = int(prow["x"]), int(prow["y"])
                cw, ch = int(prow["crop_width"]), int(prow["crop_height"])
                pred_roi[y:y + ch, x:x + cw] = patch_preds[prow["patch_id"]][:ch, :cw]
            with Image.open(roi_base / rrow["mask_path"]) as src:
                truth = np.array(src, dtype=np.int64)
            with Image.open(roi_base / rrow["valid_mask_path"]) as src:
                valid = np.array(src) == 1
            truth[~valid] = 255
            pred_roi[~valid] = 255
            cm = matrix(truth, pred_roi)
            total_cm += cm
            source_cms[rrow["source"]] += cm
            desc = _summarize_cm_dict(cm)
            roi_records.append(_roi_record(rrow, desc, cm))
            if reconstruct:
                Image.fromarray(pred_roi).save(output / "rois" / f"{rid}.png")
    else:
        win_w = _gaussian_weight(512, device="cpu")
        for rrow in tqdm(roi_rows, desc=f"slide {split} [{mode}]"):
            rid = rrow["roi_id"]
            with Image.open(roi_base / rrow["image_path"]) as src:
                roi_rgb = src.convert("RGB")
            w, h = roi_rgb.size
            prob_roi = torch.zeros((4, h, w), dtype=torch.float32)
            for sc in scales:
                sw = max(256, int(round(w * sc))) if sc != 1.0 else w
                sh = max(256, int(round(h * sc))) if sc != 1.0 else h
                work_rgb = roi_rgb if (sw == w and sh == h) else roi_rgb.resize((sw, sh), Image.Resampling.BILINEAR)
                xs = _sliding_starts(sw, 512, stride)
                ys = _sliding_starts(sh, 512, stride)
                coords = [(x, y) for y in ys for x in xs]
                prob_sum = torch.zeros((4, sh, sw), dtype=torch.float32)
                weight_sum = torch.zeros((sh, sw), dtype=torch.float32)

                for start in range(0, len(coords), batch_size):
                    batch_coords = coords[start:start + batch_size]
                    tensors = []
                    for x, y in batch_coords:
                        tile = Image.new("RGB", (512, 512), "white")
                        cw, ch = min(512, sw - x), min(512, sh - y)
                        tile.paste(work_rgb.crop((x, y, x + cw, y + ch)), (0, 0))
                        t_local = _tensor_from_rgb(tile, mean, std)
                        if context_scale > 1:
                            ctx = _extract_context_crop(work_rgb, x, y, context_scale, 512)
                            t_ctx = _tensor_from_rgb(ctx, mean, std)
                            tensors.append(torch.cat([t_local, t_ctx], dim=0))
                        else:
                            tensors.append(t_local)
                    batch_t = torch.stack(tensors).to(device, non_blocking=True)
                    probs = forward_probs(model, batch_t, dtype, tta=use_tta).cpu()
                    for idx, (x, y) in enumerate(batch_coords):
                        cw, ch = min(512, sw - x), min(512, sh - y)
                        ww = win_w[:ch, :cw]
                        prob_sum[:, y:y + ch, x:x + cw] += probs[idx, :, :ch, :cw] * ww[None]
                        weight_sum[y:y + ch, x:x + cw] += ww

                sc_prob = prob_sum / weight_sum[None].clamp_min(1e-6)
                if sw != w or sh != h:
                    sc_prob = torch.nn.functional.interpolate(
                        sc_prob.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
                    )[0]
                prob_roi += sc_prob / len(scales)
            pred_roi = prob_roi.argmax(0).numpy().astype(np.uint8)
            with Image.open(roi_base / rrow["mask_path"]) as src:
                truth = np.array(src, dtype=np.int64)
            with Image.open(roi_base / rrow["valid_mask_path"]) as src:
                valid = np.array(src) == 1
            truth[~valid] = 255
            pred_roi[~valid] = 255
            cm = matrix(truth, pred_roi)
            total_cm += cm
            source_cms[rrow["source"]] += cm
            desc = _summarize_cm_dict(cm)
            roi_records.append(_roi_record(rrow, desc, cm))
            if reconstruct:
                Image.fromarray(pred_roi).save(output / "rois" / f"{rid}.png")

            for prow in grouped_patches[rid]:
                pid = prow["patch_id"]
                x, y = int(prow["x"]), int(prow["y"])
                cw, ch = int(prow["crop_width"]), int(prow["crop_height"])
                patch_arr = np.full((512, 512), 255, dtype=np.uint8)
                patch_arr[:ch, :cw] = pred_roi[y:y + ch, x:x + cw]
                Image.fromarray(patch_arr).save(output / "patches" / f"{pid}.png")
                if save_probs:
                    p_buf = np.zeros((4, 512, 512), dtype=np.float16)
                    p_buf[:, :ch, :cw] = prob_roi[:, y:y + ch, x:x + cw].half().numpy()
                    patch_probs_map[pid] = p_buf

    overall = _summarize_cm_dict(total_cm)
    by_source = {src: _summarize_cm_dict(cm) for src, cm in sorted(source_cms.items())}
    with path.open("rb") as f:
        ckpt_sha = hashlib.file_digest(f, "sha256").hexdigest()
    metrics = {
        **overall,
        "by_source": by_source,
        "split": split,
        "mode": mode,
        "stride": stride if use_slide else 512,
        "scales": list(scales) if use_slide else [1.0],
        "checkpoint": str(path),
        "checkpoint_sha256": ckpt_sha,
        "epoch": payload.get("epoch", 0),
        "seconds": time.perf_counter() - t_start,
    }
    write_json(output / "metrics.json", metrics)

    roi_records.sort(key=lambda r: (r["miou"] if r["miou"] is not None else 1.0))
    write_json(output / "roi_metrics.json", roi_records)
    if roi_records:
        with (output / "roi_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(roi_records[0].keys()))
            writer.writeheader()
            writer.writerows(roi_records)

    if reconstruct and max_previews > 0:
        # Preview worst ROIs + key DCIS ROIs
        key_ids = {"roi_0134", "roi_0194", "roi_0153", "roi_0160", "roi_0230", "roi_0148", "roi_0145", "roi_0103", "roi_0117"}
        worst = [r["roi_id"] for r in roi_records[:max_previews]]
        preview_ids = set(worst) | (key_ids & {r["roi_id"] for r in roi_rows})
        lookup = {r["roi_id"]: r for r in roi_records}
        for rrow in roi_rows:
            rid = rrow["roi_id"]
            if rid not in preview_ids:
                continue
            with Image.open(roi_base / rrow["image_path"]) as src:
                img = src.convert("RGB")
            with Image.open(roi_base / rrow["mask_path"]) as src:
                gt = np.array(src)
            with Image.open(output / "rois" / f"{rid}.png") as src:
                pr = np.array(src)
            rec = lookup[rid]
            save_comparison(img, gt, pr, output / "previews" / f"{rid}.png",
                            f"{rid} ({rrow['source']}) | {mode} | mIoU={rec['miou']:.4f} | DCIS={rec['iou_2']}")

    if save_probs:
        ids_order = [r["patch_id"] for r in patch_rows]
        stacked = np.stack([patch_probs_map[pid] for pid in ids_order], axis=0)
        np.save(output / "probs_fp16.npy", stacked)
        write_json(output / "probs_meta.json", {"patch_ids": ids_order, "split": split, "mode": mode, "checkpoint": str(path)})

    return metrics, roi_records


def _roi_record(rrow, desc, cm):
    pc = desc["per_class"]
    return {
        "roi_id": rrow["roi_id"],
        "patient_id": rrow["patient_id"],
        "source": rrow["source"],
        "miou": desc["miou"],
        "macro_dice": desc["macro_dice"],
        "pixel_accuracy": desc["pixel_accuracy"],
        "iou_0": pc["other"]["iou"],
        "iou_1": pc["invasive_tumor"]["iou"],
        "iou_2": pc["in_situ_carcinoma"]["iou"],
        "iou_3": pc["normal_glands"]["iou"],
        "rec_2": pc["in_situ_carcinoma"]["recall"],
        "prec_2": pc["in_situ_carcinoma"]["precision"],
        "rec_3": pc["normal_glands"]["recall"],
        "prec_3": pc["normal_glands"]["precision"],
        "situ_to_invasive": int(cm[2, 1]),
        "other_to_invasive": int(cm[0, 1]),
        "other_to_situ": int(cm[0, 2]),
        "truth_2": int(cm[2, :].sum()),
        "truth_3": int(cm[3, :].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--mode", choices=["plain", "tta", "slide", "tta_slide"], default="tta")
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--no-reconstruct", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--offload-members", action="store_true")
    args = parser.parse_args()
    metrics, _ = run_inference(
        checkpoint_path=args.checkpoint,
        split=args.split,
        mode=args.mode,
        output_dir=args.output,
        batch_size=args.batch_size,
        workers=args.workers,
        stride=args.stride,
        save_probs=args.save_probs,
        reconstruct=not args.no_reconstruct,
        final=args.final,
        offload_members=args.offload_members,
        scales=args.scales,
    )
    pc = metrics["per_class"]
    ious = [pc[c]["iou"] * 100 if pc[c]["iou"] is not None else float("nan") for c in CLASS_NAMES]
    print(f"[{args.split} | {args.mode}] mIoU={metrics['miou']*100:.2f}% | MacroDice={metrics['macro_dice']*100:.2f}% | "
          f"IoU={ious[0]:.2f}/{ious[1]:.2f}/{ious[2]:.2f}/{ious[3]:.2f} ({metrics['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
