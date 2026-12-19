"""Resumable low-RAM runner for GitHub Issue #2 (v3 FP16 probabilities) and Issue #4 (K4 ablations).

Features:
- Single-pass multi-scale sliding-window inference that computes scale=1.0 and scale=0.75 in one pass
  for each member, saving ~50% GPU time while matching infer_roi.py FP16 quantization identically.
- Crash-safe checkpointing per ensemble member using memmapped FP32 accumulators (peak RAM < 3 GiB).
- Exports exact (N, 4, 512, 512) float16 .npy + ordered patch_id JSON for Validation & Test (Issue #2).
- Computes pooled mIoU, 4 class IoUs, In situ->Invasive rate, per-source (TCGA/RUMC/JB) metrics,
  per-patient 4x4 confusion matrices, and per-patch 4x4 confusion matrices (with patch_id) for Issue #4.
"""
import argparse
import csv
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from tigerseg.analyze_cases import matrix
from tigerseg.common import (
    CLASS_NAMES,
    amp_dtype,
    manifest,
    project_path,
    runtime_device,
    write_json,
)
from tigerseg.data import crop_context_view, resolve_context_scales
from tigerseg.infer_roi import (
    _gaussian_weight,
    _roi_record,
    _sliding_starts,
    _summarize_cm_dict,
    _tensor_from_rgb,
    forward_probs,
)
from tigerseg.models import build_model


BATCH_SIZE_BY_MEMBER = {
    "N11_dual_scale_kaiko_vitb8_roicrop_hier_ms": 4,
    "N8_midnight_518_roicrop_hier_ms": 4,
    "N1_phikon_v2_adapter_ms": 8,
    "N5_dual_scale_phikon_v2_roicrop_ms": 4,
    "N4_segnext_roicrop_lovasz": 16,
    "N6_dual_scale_convnext_base_roicrop": 8,
    "N12_convnext_large_clip_roicrop_hier_ms": 8,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def _infer_roi_scales(model, roi_rgb, scales, extra_scales, stride, batch_size, device, dtype, mean, std, win_w):
    """Run Gaussian stride sliding-window D4-TTA for each scale and return {scale: (4, H, W) float32 tensor}."""
    w, h = roi_rgb.size
    out = {}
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
                if extra_scales:
                    ctxs = [
                        _tensor_from_rgb(crop_context_view(work_rgb, x, y, 512, csc, out_size=512), mean, std)
                        for csc in extra_scales
                    ]
                    tensors.append(torch.cat([t_local] + ctxs, dim=0))
                else:
                    tensors.append(t_local)
            batch_t = torch.stack(tensors).to(device, non_blocking=True)
            probs = forward_probs(model, batch_t, dtype, tta=True).cpu()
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
        out[sc] = sc_prob
    return out


def _score_from_probs_memmap(probs_path: Path, split: str, data_root: str = "Tiger", label: str = ""):
    """Score a (N, 4, 512, 512) float16 memmap against official patch masks, returning full K4 breakdown."""
    arr = np.load(probs_path, mmap_mode="r")
    patch_base, patch_rows = manifest(data_root, kind="patch", split=split)
    assert arr.shape[0] == len(patch_rows), f"Shape mismatch {arr.shape[0]} vs {len(patch_rows)}"

    total_cm = np.zeros((4, 4), dtype=np.int64)
    source_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    patient_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    patch_cms = {}

    for idx, prow in enumerate(patch_rows):
        pred = np.argmax(np.array(arr[idx], dtype=np.float32), axis=0).astype(np.uint8)
        with Image.open(patch_base / prow["mask_path"]) as src:
            truth = np.array(src, dtype=np.int64)
        with Image.open(patch_base / prow["valid_mask_path"]) as src:
            valid = np.array(src) == 1
        truth[~valid] = 255
        pred[~valid] = 255
        cm = matrix(truth, pred)
        total_cm += cm
        source_cms[prow["source"]] += cm
        patient_cms[prow["patient_id"]] += cm
        patch_cms[prow["patch_id"]] = cm.astype(int).tolist()

    return _format_k4_payload(
        label=label,
        split=split,
        total_cm=total_cm,
        source_cms=source_cms,
        patient_cms=patient_cms,
        patch_cms=patch_cms,
    )


def score_from_patch_png_dir(patches_dir: Path, split: str = "validation", data_root: str = "Tiger", label: str = ""):
    """Compute exact K4 breakdown (pooled, per-source, per-patient, per-patch CMs) from saved patch PNGs."""
    patch_base, patch_rows = manifest(data_root, kind="patch", split=split)
    total_cm = np.zeros((4, 4), dtype=np.int64)
    source_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    patient_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    patch_cms = {}

    for prow in patch_rows:
        pid = prow["patch_id"]
        with Image.open(patches_dir / f"{pid}.png") as src:
            pred = np.array(src, dtype=np.int64)
        with Image.open(patch_base / prow["mask_path"]) as src:
            truth = np.array(src, dtype=np.int64)
        with Image.open(patch_base / prow["valid_mask_path"]) as src:
            valid = np.array(src) == 1
        truth[~valid] = 255
        pred[~valid] = 255
        cm = matrix(truth, pred)
        total_cm += cm
        source_cms[prow["source"]] += cm
        patient_cms[prow["patient_id"]] += cm
        patch_cms[pid] = cm.astype(int).tolist()

    return _format_k4_payload(
        label=label,
        split=split,
        total_cm=total_cm,
        source_cms=source_cms,
        patient_cms=patient_cms,
        patch_cms=patch_cms,
    )


def _format_k4_payload(label, split, total_cm, source_cms, patient_cms, patch_cms):
    overall = _summarize_cm_dict(total_cm)
    by_source = {src: _summarize_cm_dict(cm) for src, cm in sorted(source_cms.items())}
    insitu_true = float(total_cm[2, :].sum())
    insitu_to_inv = float(total_cm[2, 1] / insitu_true) if insitu_true > 0 else None
    return {
        "label": label,
        "split": split,
        "miou": overall["miou"],
        "macro_dice": overall["macro_dice"],
        "pixel_accuracy": overall["pixel_accuracy"],
        "per_class": overall["per_class"],
        "insitu_to_invasive_rate": insitu_to_inv,
        "confusion_matrix": overall["confusion_matrix"],
        "by_source": by_source,
        "per_patient_confusion": {pid: cm.astype(int).tolist() for pid, cm in sorted(patient_cms.items())},
        "per_patch_confusion": patch_cms,
    }


def _load_member_model(ckpt_path: Path, device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, config, payload


def run_v3_streaming(split: str, out_dir: Path, also_scale1: bool, data_root: str = "Tiger"):
    """Run all 7 v3 members in streaming mode, producing exact FP16 ensemble probs + optional scale=1.0 ablation."""
    cfg = yaml.safe_load(project_path("configs/N_final_v3_ensemble.yaml").read_text())
    members = cfg["members"]
    weights = np.array([float(m["weight"]) for m in members], dtype=np.float64)
    weights = weights / weights.sum()

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / f"_acc_{split}"
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "state.json"

    patch_base, patch_rows = manifest(data_root, kind="patch", split=split)
    roi_base, roi_rows = manifest(data_root, kind="roi", split=split)
    n_patches = len(patch_rows)
    patch_ids = [r["patch_id"] for r in patch_rows]
    pid_to_idx = {pid: i for i, pid in enumerate(patch_ids)}
    grouped_patches = defaultdict(list)
    for prow in patch_rows:
        grouped_patches[prow["roi_id"]].append(prow)

    acc_ms_path = work_dir / "sum_ms_fp32.npy"
    acc_s1_path = work_dir / "sum_s1_fp32.npy"

    state = json.loads(state_path.read_text()) if state_path.is_file() else {"done": []}
    if not acc_ms_path.is_file():
        mm = np.lib.format.open_memmap(acc_ms_path, mode="w+", dtype=np.float32, shape=(n_patches, 4, 512, 512))
        mm[:] = 0.0
        mm.flush()
        del mm
    if also_scale1 and not acc_s1_path.is_file():
        mm = np.lib.format.open_memmap(acc_s1_path, mode="w+", dtype=np.float32, shape=(n_patches, 4, 512, 512))
        mm[:] = 0.0
        mm.flush()
        del mm

    device = runtime_device()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    win_w = _gaussian_weight(512, device="cpu")

    for m_idx, member in enumerate(members):
        mname = member["name"]
        if mname in state["done"]:
            print(f"[SKIP] {split} member {m_idx+1}/7 already accumulated: {mname}", flush=True)
            continue

        t0 = time.perf_counter()
        wt = float(weights[m_idx])
        scales = [float(s) for s in member.get("scales", [1.0])]
        req_scales = sorted(set(scales + ([1.0] if also_scale1 else [])), reverse=True)
        stride = int(member.get("stride", 256))
        bs = BATCH_SIZE_BY_MEMBER.get(mname, 4)

        print(f"\n[RUN ] {split} member {m_idx+1}/7: {mname} | scales={scales} (req={req_scales}) | bs={bs}", flush=True)
        model, mcfg, _ = _load_member_model(project_path(member["checkpoint"]), device)
        dtype = amp_dtype(device, mcfg.get("amp", "bf16"))
        ctx_scales = resolve_context_scales(mcfg.get("context_scale", 1), mcfg.get("context_scales"))
        extra_scales = ctx_scales[1:]

        acc_ms = np.load(acc_ms_path, mmap_mode="r+")
        acc_s1 = np.load(acc_s1_path, mmap_mode="r+") if also_scale1 else None

        for rrow in tqdm(roi_rows, desc=f"{split} {mname}"):
            rid = rrow["roi_id"]
            with Image.open(roi_base / rrow["image_path"]) as src:
                roi_rgb = src.convert("RGB")
            sc_probs = _infer_roi_scales(
                model, roi_rgb, req_scales, extra_scales, stride, bs, device, dtype, mean, std, win_w
            )
            prob_ms_roi = sum(sc_probs[s] for s in scales) / float(len(scales))
            prob_s1_roi = sc_probs[1.0] if also_scale1 else None

            for prow in grouped_patches[rid]:
                pidx = pid_to_idx[prow["patch_id"]]
                x, y = int(prow["x"]), int(prow["y"])
                cw, ch = int(prow["crop_width"]), int(prow["crop_height"])

                # Match infer_roi.py exact FP16 quantization before ensemble linear blend
                buf_ms = np.zeros((4, 512, 512), dtype=np.float16)
                buf_ms[:, :ch, :cw] = prob_ms_roi[:, y:y + ch, x:x + cw].half().numpy()
                acc_ms[pidx] += buf_ms.astype(np.float32) * wt

                if also_scale1:
                    buf_s1 = np.zeros((4, 512, 512), dtype=np.float16)
                    buf_s1[:, :ch, :cw] = prob_s1_roi[:, y:y + ch, x:x + cw].half().numpy()
                    acc_s1[pidx] += buf_s1.astype(np.float32) * wt

        acc_ms.flush()
        del acc_ms
        if acc_s1 is not None:
            acc_s1.flush()
            del acc_s1
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        state["done"].append(mname)
        state.setdefault("seconds", {})[mname] = round(elapsed, 1)
        write_json(state_path, state)
        print(f"[DONE] {split} {mname} in {elapsed:.1f}s ({len(state['done'])}/7)", flush=True)

    # Finalize FP16 output(s) and score directly from saved FP16 .npy
    ms_out_npy = out_dir / f"N_final_v3_ensemble_{split}_probs_fp16.npy"
    acc_ms = np.load(acc_ms_path, mmap_mode="r")
    fp16_mm = np.lib.format.open_memmap(ms_out_npy, mode="w+", dtype=np.float16, shape=(n_patches, 4, 512, 512))
    for s in range(0, n_patches, 16):
        e = min(s + 16, n_patches)
        fp16_mm[s:e] = np.array(acc_ms[s:e], dtype=np.float32).astype(np.float16)
    fp16_mm.flush()
    del fp16_mm, acc_ms

    ms_sha = _sha256_file(ms_out_npy)
    ms_k4 = _score_from_probs_memmap(ms_out_npy, split=split, data_root=data_root, label=f"N_final_v3_ensemble_{split}")
    write_json(
        out_dir / f"N_final_v3_ensemble_{split}_patch_ids.json",
        {
            "model": "N_final_v3_ensemble",
            "split": split,
            "npy_file": ms_out_npy.name,
            "npy_sha256": ms_sha,
            "shape": [n_patches, 4, 512, 512],
            "dtype": "float16",
            "class_order": CLASS_NAMES,
            "verified_miou": ms_k4["miou"],
            "verified_macro_dice": ms_k4["macro_dice"],
            "patch_ids": patch_ids,
        },
    )
    write_json(out_dir / f"k4_N_final_v3_ensemble_{split}_ms.json", ms_k4)
    print(
        f"\n>>> VERIFIED {split} N_final_v3_ensemble (FP16 .npy): "
        f"mIoU={ms_k4['miou']*100:.2f}% | Dice={ms_k4['macro_dice']*100:.2f}% | "
        f"DCIS={ms_k4['per_class']['in_situ_carcinoma']['iou']*100:.2f}% | "
        f"Norm={ms_k4['per_class']['normal_glands']['iou']*100:.2f}% | "
        f"IS->Inv={ms_k4['insitu_to_invasive_rate']*100:.2f}%",
        flush=True,
    )

    if also_scale1:
        s1_out_npy = work_dir / f"N_final_v3_ensemble_{split}_scale1_probs_fp16.npy"
        acc_s1 = np.load(acc_s1_path, mmap_mode="r")
        s1_mm = np.lib.format.open_memmap(s1_out_npy, mode="w+", dtype=np.float16, shape=(n_patches, 4, 512, 512))
        for s in range(0, n_patches, 16):
            e = min(s + 16, n_patches)
            s1_mm[s:e] = np.array(acc_s1[s:e], dtype=np.float32).astype(np.float16)
        s1_mm.flush()
        del s1_mm, acc_s1

        s1_k4 = _score_from_probs_memmap(s1_out_npy, split=split, data_root=data_root, label=f"N_final_v3_ensemble_{split}_scale1_only")
        write_json(out_dir / f"k4_N_final_v3_ensemble_{split}_scale1.json", s1_k4)
        print(
            f">>> VERIFIED {split} N_final_v3_ensemble SCALE-1.0-ONLY: "
            f"mIoU={s1_k4['miou']*100:.2f}% | Dice={s1_k4['macro_dice']*100:.2f}% | "
            f"DCIS={s1_k4['per_class']['in_situ_carcinoma']['iou']*100:.2f}% | "
            f"Norm={s1_k4['per_class']['normal_glands']['iou']*100:.2f}% | "
            f"IS->Inv={s1_k4['insitu_to_invasive_rate']*100:.2f}%",
            flush=True,
        )
        # Clean up large temporary scale1 fp16 + fp32 accumulators after scoring
        s1_out_npy.unlink(missing_ok=True)
        acc_s1_path.unlink(missing_ok=True)

    acc_ms_path.unlink(missing_ok=True)


def run_single_ckpt_dual_scale_val(checkpoint_path: Path, run_dir: Path, data_root: str = "Tiger", batch_size: int = 8):
    """Evaluate a single checkpoint at scale=[1.0] AND scale=[1.0, 0.75] on Validation in ONE pass."""
    device = runtime_device()
    model, mcfg, payload = _load_member_model(checkpoint_path, device)
    dtype = amp_dtype(device, mcfg.get("amp", "bf16"))
    ctx_scales = resolve_context_scales(mcfg.get("context_scale", 1), mcfg.get("context_scales"))
    extra_scales = ctx_scales[1:]

    patch_base, patch_rows = manifest(data_root, kind="patch", split="validation")
    roi_base, roi_rows = manifest(data_root, kind="roi", split="validation")
    grouped_patches = defaultdict(list)
    for prow in patch_rows:
        grouped_patches[prow["roi_id"]].append(prow)

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    win_w = _gaussian_weight(512, device="cpu")

    ev_s1 = run_dir / "evaluation" / "validation_tta_slide"
    ev_ms = run_dir / "evaluation" / "validation_tta_slide_ms"
    for d in (ev_s1, ev_ms):
        (d / "patches").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    roi_recs = {"s1": [], "ms": []}
    for rrow in tqdm(roi_rows, desc=f"eval dual {run_dir.name}"):
        rid = rrow["roi_id"]
        with Image.open(roi_base / rrow["image_path"]) as src:
            roi_rgb = src.convert("RGB")
        sc_probs = _infer_roi_scales(
            model, roi_rgb, [1.0, 0.75], extra_scales, 256, batch_size, device, dtype, mean, std, win_w
        )
        with Image.open(roi_base / rrow["mask_path"]) as src:
            truth = np.array(src, dtype=np.int64)
        with Image.open(roi_base / rrow["valid_mask_path"]) as src:
            valid = np.array(src) == 1
        truth[~valid] = 255

        for tag, prob_roi, ev_dir in [
            ("s1", sc_probs[1.0], ev_s1),
            ("ms", 0.5 * (sc_probs[1.0] + sc_probs[0.75]), ev_ms),
        ]:
            pred_roi = prob_roi.argmax(0).numpy().astype(np.uint8)
            pred_roi[~valid] = 255
            cm = matrix(truth, pred_roi)
            roi_recs[tag].append(_roi_record(rrow, _summarize_cm_dict(cm), cm))
            for prow in grouped_patches[rid]:
                pid = prow["patch_id"]
                x, y = int(prow["x"]), int(prow["y"])
                cw, ch = int(prow["crop_width"]), int(prow["crop_height"])
                patch_arr = np.full((512, 512), 255, dtype=np.uint8)
                patch_arr[:ch, :cw] = pred_roi[y:y + ch, x:x + cw]
                Image.fromarray(patch_arr).save(ev_dir / "patches" / f"{pid}.png")

    elapsed = time.perf_counter() - t0
    ckpt_sha = _sha256_file(checkpoint_path)
    for tag, ev_dir, scales in [("s1", ev_s1, [1.0]), ("ms", ev_ms, [1.0, 0.75])]:
        k4 = score_from_patch_png_dir(ev_dir / "patches", split="validation", data_root=data_root, label=f"{run_dir.name}_{tag}")
        metrics = {
            **{k: k4[k] for k in ["miou", "macro_dice", "pixel_accuracy", "per_class", "confusion_matrix", "by_source"]},
            "insitu_to_invasive_rate": k4["insitu_to_invasive_rate"],
            "split": "validation",
            "mode": "tta_slide",
            "stride": 256,
            "scales": scales,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": ckpt_sha,
            "epoch": payload.get("epoch", 0),
            "seconds": elapsed,
        }
        write_json(ev_dir / "metrics.json", metrics)
        write_json(ev_dir / "k4_per_patient_patch_cm.json", k4)
        recs = sorted(roi_recs[tag], key=lambda r: (r["miou"] if r["miou"] is not None else 1.0))
        write_json(ev_dir / "roi_metrics.json", recs)
        with (ev_dir / "roi_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)
        print(
            f">>> {run_dir.name} ({tag} scales={scales}): "
            f"mIoU={k4['miou']*100:.2f}% | Dice={k4['macro_dice']*100:.2f}% | "
            f"DCIS={k4['per_class']['in_situ_carcinoma']['iou']*100:.2f}% | "
            f"Norm={k4['per_class']['normal_glands']['iou']*100:.2f}% | "
            f"IS->Inv={k4['insitu_to_invasive_rate']*100:.2f}%",
            flush=True,
        )


def paired_patient_bootstrap(k4_a: dict, k4_b: dict, n_boot: int = 2000, seed: int = 2026):
    """Paired patient bootstrap comparing k4_a - k4_b using saved per-patient 4x4 confusion matrices."""
    pids = sorted(k4_a["per_patient_confusion"].keys())
    assert pids == sorted(k4_b["per_patient_confusion"].keys())
    cms_a = np.array([k4_a["per_patient_confusion"][p] for p in pids], dtype=np.float64)
    cms_b = np.array([k4_b["per_patient_confusion"][p] for p in pids], dtype=np.float64)

    def _miou_dcis(cm):
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        union = cm.sum(axis=-1) + cm.sum(axis=-2) - tp
        iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
        return np.nanmean(iou, axis=-1), iou[..., 2], iou[..., 3]

    base_ma, base_da, base_na = _miou_dcis(cms_a.sum(0))
    base_mb, base_db, base_nb = _miou_dcis(cms_b.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pids), size=(n_boot, len(pids)))
    ba = cms_a[idx].sum(axis=1)
    bb = cms_b[idx].sum(axis=1)
    ma, da, na = _miou_dcis(ba)
    mb, db, nb = _miou_dcis(bb)

    dm, dd, dn = ma - mb, da - db, na - nb
    return {
        "n_patients": len(pids),
        "n_boot": n_boot,
        "a_label": k4_a["label"],
        "b_label": k4_b["label"],
        "delta_miou": float(base_ma - base_mb),
        "delta_miou_ci95": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
        "p_miou_le_0": float(np.mean(dm <= 0)),
        "delta_dcis_iou": float(base_da - base_db),
        "delta_dcis_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
        "delta_normal_iou": float(base_na - base_nb),
        "delta_normal_ci95": [float(np.percentile(dn, 2.5)), float(np.percentile(dn, 97.5))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["val-v3", "test-v3", "eval-dual", "score-all-k4"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/home/kevin/Desktop/ML_Final/output/issue2_issue4"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.phase == "val-v3":
        run_v3_streaming("validation", args.out_dir, also_scale1=True)
    elif args.phase == "test-v3":
        run_v3_streaming("test", args.out_dir, also_scale1=False)
    elif args.phase == "eval-dual":
        assert args.checkpoint and args.run_dir
        run_single_ckpt_dual_scale_val(args.checkpoint, args.run_dir, batch_size=args.batch_size)
    elif args.phase == "score-all-k4":
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        runs_root = project_path("runs")

        entries = {}
        # Load v3 ms & v3 scale1 from val-v3 output (fallback to patch PNGs for v3_ms if needed)
        v3_ms_p = out_dir / "k4_N_final_v3_ensemble_validation_ms.json"
        if v3_ms_p.is_file():
            entries["v3_ms"] = json.loads(v3_ms_p.read_text())
        else:
            entries["v3_ms"] = score_from_patch_png_dir(
                runs_root / "N_final_v3_ensemble/evaluation/validation/patches", label="N_final_v3_ensemble_validation"
            )
        v3_s1_p = out_dir / "k4_N_final_v3_ensemble_validation_scale1.json"
        if v3_s1_p.is_file():
            entries["v3_scale1"] = json.loads(v3_s1_p.read_text())

        png_targets = [
            ("N10_hier_ms", "N10_kaiko_vitb8_roicrop_hier/evaluation/validation_tta_slide_ms/patches"),
            ("N10_hier_s1", "N10_kaiko_vitb8_roicrop_hier/evaluation/validation_tta_slide/patches"),
            ("N10_no_hier_ms", "N10_ablation_no_hier/evaluation/validation_tta_slide_ms/patches"),
            ("N10_no_hier_s1", "N10_ablation_no_hier/evaluation/validation_tta_slide/patches"),
            ("N10_dcis_only_ms", "N10_ablation_dcis_only_hier/evaluation/validation_tta_slide_ms/patches"),
            ("N10_dcis_only_s1", "N10_ablation_dcis_only_hier/evaluation/validation_tta_slide/patches"),
            ("N8_hier_ms", "N8_midnight_518_roicrop_hier/evaluation/validation_tta_slide_ms/patches"),
            ("N8_hier_s1", "N8_midnight_518_roicrop_hier/evaluation/validation_tta_slide/patches"),
        ]
        for key, rel in png_targets:
            pdir = runs_root / rel
            if pdir.is_dir():
                entries[key] = score_from_patch_png_dir(pdir, split="validation", label=key)
                write_json(out_dir / f"k4_{key}.json", entries[key])

        bootstraps = {}
        pairs = [
            ("v3_ms_vs_v3_scale1", "v3_ms", "v3_scale1"),
            ("N10_hier_ms_vs_no_hier_ms", "N10_hier_ms", "N10_no_hier_ms"),
            ("N10_hier_s1_vs_no_hier_s1", "N10_hier_s1", "N10_no_hier_s1"),
            ("N10_dcis_only_ms_vs_no_hier_ms", "N10_dcis_only_ms", "N10_no_hier_ms"),
            ("N10_hier_ms_vs_dcis_only_ms", "N10_hier_ms", "N10_dcis_only_ms"),
            ("N10_hier_ms_vs_s1", "N10_hier_ms", "N10_hier_s1"),
            ("N10_no_hier_ms_vs_s1", "N10_no_hier_ms", "N10_no_hier_s1"),
        ]
        for pname, ka, kb in pairs:
            if ka in entries and kb in entries:
                bootstraps[pname] = paired_patient_bootstrap(entries[ka], entries[kb])

        summary = {
            "entries": {
                k: {
                    "miou": v["miou"],
                    "macro_dice": v["macro_dice"],
                    "iou_other": v["per_class"]["other"]["iou"],
                    "iou_invasive": v["per_class"]["invasive_tumor"]["iou"],
                    "iou_in_situ": v["per_class"]["in_situ_carcinoma"]["iou"],
                    "iou_normal": v["per_class"]["normal_glands"]["iou"],
                    "insitu_to_invasive_rate": v["insitu_to_invasive_rate"],
                    "by_source": {
                        s: {
                            "miou": sd["miou"],
                            "iou_in_situ": sd["per_class"]["in_situ_carcinoma"]["iou"],
                            "iou_normal": sd["per_class"]["normal_glands"]["iou"],
                        }
                        for s, sd in v["by_source"].items()
                    },
                    "per_patient_confusion": v["per_patient_confusion"],
                }
                for k, v in entries.items()
            },
            "paired_patient_bootstrap": bootstraps,
        }
        write_json(out_dir / "k4_ablation_summary.json", summary)
        # Also write per-patch confusion matrices in a separate clean JSON (small ~1.5 MB)
        write_json(
            out_dir / "k4_per_patch_confusion.json",
            {k: v["per_patch_confusion"] for k, v in entries.items()},
        )
        print("\n=== K4 ABLATION SUMMARY (Validation) ===")
        for k, v in summary["entries"].items():
            bs = v["by_source"]
            print(
                f"  {k:22s}: mIoU={v['miou']*100:5.2f}% | IoU={v['iou_other']*100:4.1f}/{v['iou_invasive']*100:4.1f}/"
                f"{v['iou_in_situ']*100:4.1f}/{v['iou_normal']*100:4.1f} | IS->Inv={v['insitu_to_invasive_rate']*100:5.2f}% | "
                f"TCGA={bs['TCGA']['miou']*100:4.1f}(IS {bs['TCGA']['iou_in_situ']*100:4.1f}) "
                f"RUMC={bs['RUMC']['miou']*100:4.1f}(IS {bs['RUMC']['iou_in_situ']*100:4.1f}) "
                f"JB={bs['JB']['miou']*100:4.1f}(IS {bs['JB']['iou_in_situ']*100:4.1f})"
            )
        print("\n=== PAIRED PATIENT BOOTSTRAP (B=2000) ===")
        for pname, b in bootstraps.items():
            lo, hi = b["delta_miou_ci95"]
            dlo, dhi = b["delta_dcis_ci95"]
            print(
                f"  {pname:32s}: d_mIoU={b['delta_miou']*100:+.2f}% [{lo*100:+.2f}%, {hi*100:+.2f}%] p={b['p_miou_le_0']:.4f} | "
                f"d_DCIS={b['delta_dcis_iou']*100:+.2f}% [{dlo*100:+.2f}%, {dhi*100:+.2f}%]"
            )


if __name__ == "__main__":
    main()
