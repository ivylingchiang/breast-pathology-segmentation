"""Principled probability ensembling, patient-disjoint nested CV, and bootstrap evaluation."""
import csv
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from .analyze_cases import describe, matrix
from .common import CLASS_NAMES, manifest, project_path, write_json
from .infer_roi import _roi_record, _summarize_cm_dict
from .metrics import confusion_matrix, summarize
from .visualize import save_comparison


def load_patch_targets(data_root, split="validation"):
    patch_base, patch_rows = manifest(data_root, kind="patch", split=split)
    targets = []
    for row in patch_rows:
        with Image.open(patch_base / row["mask_path"]) as src:
            mask = np.array(src, dtype=np.uint8)
        with Image.open(patch_base / row["valid_mask_path"]) as src:
            valid = np.array(src) == 1
        mask[~valid] = 255
        targets.append(mask)
    return patch_rows, np.stack(targets, axis=0)


def _normalize_weights_and_mode(probs_list, weights, mode):
    weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(probs_list):
        raise ValueError("weights length must match probs_list length")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    if mode not in {"linear", "log"}:
        raise ValueError(f"Unsupported blend mode: {mode}")
    weights = weights / weights.sum()
    return [(float(w), p) for w, p in zip(weights, probs_list) if w > 0]


def _blend_slice(active, slc, mode="linear", dev=torch.device("cpu")):
    acc = None
    for wt, p in active:
        t = torch.from_numpy(np.array(p[slc], dtype=np.float32)).to(dev)
        term = t.clamp_min(1e-5).log() * wt if mode == "log" else t * wt
        acc = term if acc is None else acc + term
    if mode == "log":
        acc = acc.softmax(dim=1)
    return acc


def blend_probabilities(probs_list, weights, mode="linear", chunk_size=16, device="cpu"):
    """Blend N probability arrays/memmaps of shape (M, 4, H, W) using linear or log-prob averaging."""
    active = _normalize_weights_and_mode(probs_list, weights, mode)
    n_items = len(probs_list[0])
    out = np.empty(probs_list[0].shape, dtype=np.float32) if isinstance(probs_list[0], np.ndarray) else torch.empty(
        probs_list[0].shape, dtype=torch.float32
    )
    dev = torch.device(device)
    for start in range(0, n_items, chunk_size):
        end = min(start + chunk_size, n_items)
        acc_cpu = _blend_slice(active, slice(start, end), mode=mode, dev=dev).detach().cpu()
        if isinstance(out, np.ndarray):
            out[start:end] = acc_cpu.numpy()
        else:
            out[start:end] = acc_cpu
    return out


def blend_argmax_chunked(probs_list, weights, mode="linear", chunk_size=16, device="cpu"):
    """Compute hard predictions (M, H, W) uint8 directly in small chunks to minimize RAM footprint."""
    active = _normalize_weights_and_mode(probs_list, weights, mode)
    n_items, _, h, w = probs_list[0].shape
    preds = torch.empty((n_items, h, w), dtype=torch.uint8)
    dev = torch.device(device)
    for start in range(0, n_items, chunk_size):
        end = min(start + chunk_size, n_items)
        acc = _blend_slice(active, slice(start, end), mode=mode, dev=dev)
        preds[start:end] = acc.argmax(dim=1).to(torch.uint8).cpu()
    return preds


def patient_confusion_matrices(preds, targets, patient_ids, device="cpu"):
    """Aggregate 4x4 confusion matrices grouped strictly by patient_id with minimal memory."""
    dev = torch.device(device)
    preds_arr = preds.numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
    tgts_arr = targets.numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    by_patient = {}
    idx_by_patient = defaultdict(list)
    for idx, pid in enumerate(patient_ids):
        idx_by_patient[pid].append(idx)
    for pid, idxs in idx_by_patient.items():
        p_t = torch.as_tensor(preds_arr[idxs], dtype=torch.int64, device=dev)
        t_t = torch.as_tensor(tgts_arr[idxs], dtype=torch.int64, device=dev)
        by_patient[pid] = confusion_matrix(p_t, t_t).cpu().numpy()
    return by_patient


def _blend_patient_confusion_matrices(probs_list, weights, targets_cpu, patient_ids, mode="linear", chunk_size=16, device="cpu"):
    """Compute per-patient 4x4 confusion matrices chunked directly from arrays/memmaps with minimal RAM."""
    active = _normalize_weights_and_mode(probs_list, weights, mode)
    dev = torch.device(device)
    by_patient = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    n_items = len(probs_list[0])
    for start in range(0, n_items, chunk_size):
        end = min(start + chunk_size, n_items)
        acc = _blend_slice(active, slice(start, end), mode=mode, dev=dev)
        pred_chunk = acc.argmax(dim=1)
        tgt_chunk = torch.as_tensor(np.asarray(targets_cpu[start:end]), dtype=torch.int64, device=dev)
        for local_i, global_i in enumerate(range(start, end)):
            pid = patient_ids[global_i]
            by_patient[pid] += confusion_matrix(pred_chunk[local_i], tgt_chunk[local_i]).cpu().numpy()
    return dict(by_patient)


def score_patient_subset(patient_cms, patients):
    total = np.zeros((4, 4), dtype=np.int64)
    for pid in patients:
        total += patient_cms[pid]
    return summarize(total)


def simplex_weight_grid(n_models, step=0.05):
    """Generate normalized weight vectors on a regular grid summing to 1."""
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("1.0 must be an integer multiple of step")
    out = []

    def _rec(idx, rem, cur):
        if idx == n_models - 1:
            out.append(tuple(round(v * step, 6) for v in (*cur, rem)))
            return
        for k in range(rem + 1):
            _rec(idx + 1, rem - k, (*cur, k))

    _rec(0, units, ())
    return out


def nested_patient_cv_search(probs_list, targets, patient_ids, candidate_configs, n_folds=5, random_splits=20, seed=42, device="cpu"):
    """Evaluate ensemble configs with strict patient-disjoint K-fold & random 50/50 CV.

    candidate_configs: list of (mode, weights_tuple).
    Returns out-of-fold / held-out split summaries with zero label leakage.
    """
    unique_patients = sorted(set(patient_ids))
    targets_cpu = targets.numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
    cand_cms = [
        _blend_patient_confusion_matrices(probs_list, w, targets_cpu, patient_ids, mode=mode, device=device)
        for mode, w in candidate_configs
    ]

    rng = np.random.default_rng(seed)
    shuffled = list(unique_patients)
    rng.shuffle(shuffled)
    folds = [shuffled[i::n_folds] for i in range(n_folds)]

    oof_cm = np.zeros((4, 4), dtype=np.int64)
    fold_records = []
    for f_idx, eval_pats in enumerate(folds):
        fit_pats = [p for p in unique_patients if p not in set(eval_pats)]
        best_idx = max(range(len(candidate_configs)), key=lambda i: score_patient_subset(cand_cms[i], fit_pats)["miou"])
        eval_res = score_patient_subset(cand_cms[best_idx], eval_pats)
        for p in eval_pats:
            oof_cm += cand_cms[best_idx][p]
        fold_records.append({
            "fold": f_idx,
            "selected": {"mode": candidate_configs[best_idx][0], "weights": list(candidate_configs[best_idx][1])},
            "eval_miou": eval_res["miou"],
            "eval_macro_dice": eval_res["macro_dice"],
        })

    oof_summary = summarize(oof_cm)

    half_n = len(unique_patients) // 2
    half_scores = []
    half_configs = []
    for _ in range(random_splits):
        perm = list(rng.permutation(unique_patients))
        fit_pats, eval_pats = perm[:half_n], perm[half_n:]
        best_idx = max(range(len(candidate_configs)), key=lambda i: score_patient_subset(cand_cms[i], fit_pats)["miou"])
        eval_res = score_patient_subset(cand_cms[best_idx], eval_pats)
        half_scores.append(eval_res["miou"])
        half_configs.append(candidate_configs[best_idx])

    return {
        "oof_pooled": oof_summary,
        "folds": fold_records,
        "half_split_miou_mean": float(np.mean(half_scores)),
        "half_split_miou_std": float(np.std(half_scores)),
        "half_split_scores": [float(s) for s in half_scores],
    }


def paired_patient_bootstrap(preds_model, preds_baseline, targets, patient_ids, n_boot=2000, seed=42):
    """Cluster bootstrap over patients comparing preds_model vs preds_baseline."""
    cm_a = patient_confusion_matrices(preds_model, targets, patient_ids)
    cm_b = patient_confusion_matrices(preds_baseline, targets, patient_ids)
    patients = sorted(cm_a.keys())
    n_p = len(patients)
    rng = np.random.default_rng(seed)

    obs_a = score_patient_subset(cm_a, patients)
    obs_b = score_patient_subset(cm_b, patients)
    deltas_miou = np.empty(n_boot, dtype=np.float64)
    deltas_dice = np.empty(n_boot, dtype=np.float64)
    deltas_cls = np.empty((n_boot, 4), dtype=np.float64)

    for b in range(n_boot):
        sample = rng.integers(0, n_p, size=n_p)
        tot_a = np.zeros((4, 4), dtype=np.int64)
        tot_b = np.zeros((4, 4), dtype=np.int64)
        for idx in sample:
            pid = patients[int(idx)]
            tot_a += cm_a[pid]
            tot_b += cm_b[pid]
        sa = summarize(tot_a)
        sb = summarize(tot_b)
        deltas_miou[b] = sa["miou"] - sb["miou"]
        deltas_dice[b] = sa["macro_dice"] - sb["macro_dice"]
        for c, cname in enumerate(CLASS_NAMES):
            va = sa["per_class"][cname]["iou"]
            vb = sb["per_class"][cname]["iou"]
            deltas_cls[b, c] = np.nan if (va is None or vb is None) else (va - vb)

    def _ci(arr):
        valid = arr[np.isfinite(arr)]
        return {
            "ci95_low": float(np.percentile(valid, 2.5)) if len(valid) else None,
            "ci95_high": float(np.percentile(valid, 97.5)) if len(valid) else None,
            "p_one_sided": float((valid <= 0).mean()) if len(valid) else None,
        }

    return {
        "n_patients": n_p,
        "n_boot": n_boot,
        "model_miou": obs_a["miou"],
        "baseline_miou": obs_b["miou"],
        "delta_miou": obs_a["miou"] - obs_b["miou"],
        "miou_ci": _ci(deltas_miou),
        "delta_macro_dice": obs_a["macro_dice"] - obs_b["macro_dice"],
        "macro_dice_ci": _ci(deltas_dice),
        "per_class_delta": {
            cname: {
                "delta_iou": (obs_a["per_class"][cname]["iou"] - obs_b["per_class"][cname]["iou"]),
                **_ci(deltas_cls[:, c]),
            }
            for c, cname in enumerate(CLASS_NAMES)
        },
    }


def export_ensemble_evaluation(
    probs_paths,
    weights,
    mode="linear",
    split="validation",
    data_root="Tiger",
    output_dir=None,
    member_names=None,
    save_probs=False,
    max_previews=10,
    final=False,
    device="cpu",
):
    """Reconstruct stitched ROI masks, patch PNGs, previews, and metrics.json from saved member probs."""
    if split == "test" and not final:
        raise ValueError("Test ensemble export requires final=True after freezing the system.")
    out = project_path(output_dir)
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")

    probs_list = [np.load(project_path(p), mmap_mode="r") for p in probs_paths]
    active = _normalize_weights_and_mode(probs_list, weights, mode)
    dev = torch.device(device)
    patch_base, patch_rows = manifest(data_root, kind="patch", split=split)
    roi_base, roi_rows = manifest(data_root, kind="roi", split=split)
    grouped = defaultdict(list)
    for idx, prow in enumerate(patch_rows):
        grouped[prow["roi_id"]].append((idx, prow))

    (out / "patches").mkdir(parents=True)
    (out / "rois").mkdir(parents=True)
    (out / "previews").mkdir(parents=True)
    out_memmap = (
        np.lib.format.open_memmap(out / "probs_fp16.npy", mode="w+", dtype=np.float16, shape=probs_list[0].shape)
        if save_probs else None
    )

    total_cm = np.zeros((4, 4), dtype=np.int64)
    source_cms = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    roi_records = []

    for rrow in roi_rows:
        rid = rrow["roi_id"]
        w, h = int(rrow["width"]), int(rrow["height"])
        prob_roi = np.zeros((4, h, w), dtype=np.float32)
        count_roi = np.zeros((h, w), dtype=np.float32)
        roi_items = grouped[rid]
        for start in range(0, len(roi_items), 16):
            batch_items = roi_items[start:start + 16]
            idxs = [p_idx for p_idx, _ in batch_items]
            blended_batch = _blend_slice(active, idxs, mode=mode, dev=dev).detach().cpu().numpy()
            for local_j, (p_idx, prow) in enumerate(batch_items):
                x, y = int(prow["x"]), int(prow["y"])
                cw, ch = int(prow["crop_width"]), int(prow["crop_height"])
                prob_roi[:, y:y + ch, x:x + cw] += blended_batch[local_j, :, :ch, :cw]
                count_roi[y:y + ch, x:x + cw] += 1.0
                if out_memmap is not None:
                    out_memmap[p_idx] = blended_batch[local_j].astype(np.float16)
        prob_roi /= np.maximum(count_roi[None], 1e-6)
        pred_roi = prob_roi.argmax(0).astype(np.uint8)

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
        Image.fromarray(pred_roi).save(out / "rois" / f"{rid}.png")

        for p_idx, prow in grouped[rid]:
            pid = prow["patch_id"]
            x, y = int(prow["x"]), int(prow["y"])
            cw, ch = int(prow["crop_width"]), int(prow["crop_height"])
            patch_arr = np.full((512, 512), 255, dtype=np.uint8)
            patch_arr[:ch, :cw] = pred_roi[y:y + ch, x:x + cw]
            Image.fromarray(patch_arr).save(out / "patches" / f"{pid}.png")

    overall = _summarize_cm_dict(total_cm)
    by_source = {src: _summarize_cm_dict(cm) for src, cm in sorted(source_cms.items())}
    metrics = {
        **overall,
        "by_source": by_source,
        "split": split,
        "mode": f"ensemble_{mode}",
        "members": member_names or [str(p) for p in probs_paths],
        "weights": [float(w) for w in weights],
    }
    write_json(out / "metrics.json", metrics)

    roi_records.sort(key=lambda r: (r["miou"] if r["miou"] is not None else 1.0))
    write_json(out / "roi_metrics.json", roi_records)
    if roi_records:
        with (out / "roi_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(roi_records[0].keys()))
            writer.writeheader()
            writer.writerows(roi_records)

    if max_previews > 0:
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
            with Image.open(out / "rois" / f"{rid}.png") as src:
                pr = np.array(src)
            rec = lookup[rid]
            save_comparison(img, gt, pr, out / "previews" / f"{rid}.png",
                            f"{rid} ({rrow['source']}) | ensemble_{mode} | mIoU={rec['miou']:.4f} | DCIS={rec['iou_2']}")

    if out_memmap is not None:
        out_memmap.flush()
        del out_memmap
    return metrics, roi_records
