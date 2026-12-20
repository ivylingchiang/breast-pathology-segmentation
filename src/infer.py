"""Inference helpers shared by predict.py, ensemble.py and make_soft_labels.py.

Probabilities are stored as uint8 (p * 255, rounded) with shape (N, C, H, W),
in the split's patch-id order. That is about 0.8 GB for Validation.

Modes:
    plain   one forward pass per patch
    tta     average softmax over the 8 D4 flips/rotations
    slide   run on the full ROI with overlapping windows (stride = crop / 2,
            Gaussian-weighted), then cut each patch out. Uses neighbouring
            patches' *images* (never labels); needs ALLOW_ROI_CONTEXT=1.
    sNN     wider view at scale NN/100 (s75, s50): each patch is predicted from a
            window of 512 / scale native pixels centred on it, shrunk to 512 px
            (cells at that scale), and its own part of the output is cut back out.
            Same ROI-context rule as slide. Combines with tta (tta_s75).
    slide512    (week 7) overlapping 512 px windows over the whole ROI, stride 256,
                Gaussian-weighted, always with D4 TTA. Unlike slide, the window is the
                training crop (512) whatever the model's crop. Same ROI-context rule.
    slide512ms  slide512 averaged with the same pass on the ROI scaled to 0.75
                (as exp/segnext-fusion's tta_slide_ms). The two base members of the
                final model ens_w7 use it (results/final_w7/ensemble.json).
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .config import from_dict
from .data import (IGNORE_INDEX, NUM_CLASSES, PATCH, PatchDataset, crop_with_pad, load_manifest, normalize,
                   read_ids, roi_paths)
from .metrics import batch_confusion, metrics_from_cm
from .models import build_model, with_scale

ROOT = Path(__file__).resolve().parents[1]


def roi_context_allowed():
    return os.environ.get("ALLOW_ROI_CONTEXT", "0") == "1"


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = from_dict(ckpt["config"])
    model = build_model(cfg, pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
    # data.scale != 1: the model takes native-resolution input and resizes it itself.
    return with_scale(model, cfg).to(device).eval(), cfg


def autocast_for(device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return lambda: torch.autocast("cuda", dtype=dtype)
    from contextlib import nullcontext

    return nullcontext


@torch.no_grad()
def forward_probs(model, images, autocast, tta):
    """Softmax probabilities (B, C, H, W) in float32, optionally D4-averaged."""
    if not tta:
        with autocast():
            return model(images).float().softmax(1)
    acc = None
    for flip in (False, True):
        x = images.flip(3) if flip else images
        for k in range(4):
            xk = torch.rot90(x, k, (2, 3))
            with autocast():
                p = model(xk).float().softmax(1)
            p = torch.rot90(p, -k, (2, 3))
            if flip:
                p = p.flip(3)
            acc = p if acc is None else acc + p
    return acc / 8.0


def to_uint8(p):
    return (p.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)


@torch.no_grad()
def predict_patches(model, data_root, split, device, tta=False, batch_size=8, num_workers=4):
    """Yields (start_index, uint8 probs (B, C, H, W) on CPU) in id order."""
    ds = PatchDataset(data_root, split, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    autocast = autocast_for(device)
    start = 0
    for batch in loader:
        p = forward_probs(model, batch["image"].to(device), autocast, tta)
        yield start, to_uint8(p).cpu()
        start += p.shape[0]


def _gauss_window(size, device):
    ax = torch.linspace(-1, 1, size, device=device)
    g = torch.exp(-(ax ** 2) / (2 * 0.5 ** 2))
    return (g[:, None] * g[None, :]).clamp(min=1e-3)


@torch.no_grad()
def predict_slide(model, data_root, split, device, crop=1024, tta=False, batch_size=4, max_rois=None):
    """Yields (start_index, uint8 probs) per ROI, in patch-id order of the split."""
    if not roi_context_allowed():
        raise RuntimeError("slide inference uses neighbouring patches; set ALLOW_ROI_CONTEXT=1 if the TAs allow it")
    autocast = autocast_for(device)
    ids = read_ids(data_root, split)
    pos = {pid: i for i, pid in enumerate(ids)}
    man = load_manifest(str(data_root)).set_index("patch_id").loc[ids]
    out = torch.zeros((len(ids), NUM_CLASSES, PATCH, PATCH), dtype=torch.uint8)
    stride = crop // 2
    win = _gauss_window(crop, device)
    for r_i, (rid, rows) in enumerate(man.groupby("roi_id", sort=False)):
        if max_rois is not None and r_i >= max_rois:
            break
        ipath, _ = roi_paths(data_root, split, rid)
        img = np.load(ipath, mmap_mode="r")
        # Cover every patch, including the padded part past the ROI edge, with
        # half a stride of margin so border pixels are also seen off-centre.
        eh = max(img.shape[0], int(rows["y"].max()) + PATCH)
        ew = max(img.shape[1], int(rows["x"].max()) + PATCH)

        def starts(extent):
            s = [-(stride // 2)]
            while s[-1] + crop < extent + stride // 2:
                s.append(s[-1] + stride)
            return s

        ys, xs = starts(eh), starts(ew)
        y_off = x_off = stride // 2
        H, W = ys[-1] + crop + y_off, xs[-1] + crop + x_off
        acc = torch.zeros((NUM_CLASSES, H, W), device=device)
        wsum = torch.zeros((H, W), device=device)
        coords = [(y, x) for y in ys for x in xs]
        for i in range(0, len(coords), batch_size):
            chunk = coords[i:i + batch_size]
            batch = torch.stack([normalize(crop_with_pad(img, y, x, crop, 255)) for y, x in chunk]).to(device)
            p = forward_probs(model, batch, autocast, tta)
            for (y, x), pk in zip(chunk, p):
                acc[:, y + y_off:y + y_off + crop, x + x_off:x + x_off + crop] += pk * win
                wsum[y + y_off:y + y_off + crop, x + x_off:x + x_off + crop] += win
        probs = acc / wsum.clamp(min=1e-6)
        for pid, r in rows.iterrows():
            y, x = int(r["y"]) + y_off, int(r["x"]) + x_off
            out[pos[pid]] = to_uint8(probs[:, y:y + PATCH, x:x + PATCH]).cpu()
    yield 0, out


@torch.no_grad()
def _slide_canvas(model, canvas, crop, autocast, device, batch_size=4):
    """Probabilities (C, h, w) over a uint8 HxWx3 canvas: D4 TTA on Gaussian-weighted windows
    (stride crop / 2), with the same window grid as predict_slide."""
    h, w = canvas.shape[:2]
    stride = crop // 2
    win = _gauss_window(crop, device)

    def starts(extent):
        s = [-(stride // 2)]
        while s[-1] + crop < extent + stride // 2:
            s.append(s[-1] + stride)
        return s

    ys, xs = starts(h), starts(w)
    off = stride // 2
    H, W = ys[-1] + crop + off, xs[-1] + crop + off
    acc = torch.zeros((NUM_CLASSES, H, W), device=device)
    wsum = torch.zeros((H, W), device=device)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        imgs = torch.stack([normalize(crop_with_pad(canvas, y, x, crop, 255)) for y, x in chunk]).to(device)
        p = forward_probs(model, imgs, autocast, tta=True)
        for (y, x), pk in zip(chunk, p):
            acc[:, y + off:y + off + crop, x + off:x + off + crop] += pk * win
            wsum[y + off:y + off + crop, x + off:x + off + crop] += win
    return (acc / wsum.clamp(min=1e-6))[:, off:off + h, off:off + w]


@torch.no_grad()
def predict_slide_ms(model, data_root, split, device, crop=512, scales=(1.0, 0.75), batch_size=4, max_rois=None):
    """Modes slide512 (scales (1.0,)) and slide512ms (scales (1.0, 0.75)). Yields (0, uint8 probs).

    Per ROI: a white canvas that covers every patch (ROI image plus the padding past its edge),
    D4-TTA windows of `crop` px at each scale, each scale's map resized back to the canvas
    (bilinear), averaged over scales, then each patch is cut out. This is the code that made
    ens_w7's member probabilities (results/slide_check/slide_check.py, results/final_w7).
    """
    import torch.nn.functional as F

    if not roi_context_allowed():
        raise RuntimeError("slide inference uses neighbouring patches; set ALLOW_ROI_CONTEXT=1 if the TAs allow it")
    autocast = autocast_for(device)
    ids = read_ids(data_root, split)
    pos = {pid: i for i, pid in enumerate(ids)}
    man = load_manifest(str(data_root)).set_index("patch_id").loc[ids]
    out = torch.zeros((len(ids), NUM_CLASSES, PATCH, PATCH), dtype=torch.uint8)
    for r_i, (rid, rows) in enumerate(man.groupby("roi_id", sort=False)):
        if max_rois is not None and r_i >= max_rois:
            break
        img = np.load(roi_paths(data_root, split, rid)[0])
        eh = max(img.shape[0], int(rows["y"].max()) + PATCH)
        ew = max(img.shape[1], int(rows["x"].max()) + PATCH)
        canvas = np.full((eh, ew, 3), 255, np.uint8)
        canvas[:img.shape[0], :img.shape[1]] = img
        probs = None
        for s in scales:
            if s == 1.0:
                p = _slide_canvas(model, canvas, crop, autocast, device, batch_size)
            else:
                small = np.asarray(Image.fromarray(canvas).resize((round(ew * s), round(eh * s)),
                                                                   Image.Resampling.BILINEAR))
                p = _slide_canvas(model, small, crop, autocast, device, batch_size)
                p = F.interpolate(p[None], size=(eh, ew), mode="bilinear", align_corners=False)[0]
            probs = p if probs is None else probs + p
        probs = probs / len(scales)
        for pid, r in rows.iterrows():
            y, x = int(r["y"]), int(r["x"])
            out[pos[pid]] = to_uint8(probs[:, y:y + PATCH, x:x + PATCH]).cpu()
    yield 0, out


SLIDE_MS_MODES = {"slide512": (1.0,), "slide512ms": (1.0, 0.75)}


def view_scale(mode):
    """The wider-view scale of a mode such as "tta_s75" (0.75), or None."""
    for tok in mode.split("_"):
        if len(tok) > 1 and tok[0] == "s" and tok[1:].isdigit():
            return int(tok[1:]) / 100.0
    return None


@torch.no_grad()
def predict_context(model, data_root, split, device, scale, tta=False, batch_size=8, limit=None):
    """Wider-view inference (mode sNN). Yields (start_index, uint8 probs) in patch-id order.

    Each patch is predicted from a native window of PATCH / scale px centred on it, cut from the
    ROI image with white padding past its edge (as the course patches are padded), shrunk to PATCH
    px with area interpolation (as RoiCropDataset does at data.scale), and the patch's own part of
    the upsampled output is kept. Uses neighbouring patches' images, never labels.
    """
    import cv2
    import torch.nn.functional as F

    if not roi_context_allowed():
        raise RuntimeError("wider-view inference uses neighbouring patches; set ALLOW_ROI_CONTEXT=1 if the TAs allow it")
    if not 0 < scale < 1:
        raise ValueError(f"view scale must be in (0, 1), got {scale}")
    autocast = autocast_for(device)
    ids = read_ids(data_root, split)
    man = load_manifest(str(data_root)).set_index("patch_id").loc[ids]
    win = int(round(PATCH / scale))
    off = (win - PATCH) // 2
    n = len(ids) if limit is None else min(limit, len(ids))
    img, img_rid = None, None
    start, batch = 0, []

    def run(images):
        p = forward_probs(model, torch.stack(images).to(device), autocast, tta)
        p = F.interpolate(p, size=(win, win), mode="bilinear", align_corners=False)
        return to_uint8(p[:, :, off:off + PATCH, off:off + PATCH]).cpu()

    for i in range(n):
        r = man.iloc[i]
        if r["roi_id"] != img_rid:
            img_rid = r["roi_id"]
            img = np.load(roi_paths(data_root, split, img_rid)[0], mmap_mode="r")
        crop = crop_with_pad(img, int(r["y"]) - off, int(r["x"]) - off, win, 255)
        crop = cv2.resize(np.ascontiguousarray(crop), (PATCH, PATCH), interpolation=cv2.INTER_AREA)
        batch.append(normalize(crop))
        if len(batch) == batch_size:
            yield start, run(batch)
            start, batch = i + 1, []
    if batch:
        yield start, run(batch)


def predict_split(model, cfg, split, device, mode="plain", batch_size=8, limit=None):
    """Full uint8 prob array (N, C, H, W) for a split.

    limit (smoke tests only): predict roughly the first `limit` patches (or 2
    ROIs in slide mode); the rest stay 0.
    """
    data_root = ROOT / cfg["data_root"]
    n = len(read_ids(data_root, split))
    out = torch.zeros((n, NUM_CLASSES, PATCH, PATCH), dtype=torch.uint8)
    tta = "tta" in mode
    if mode in SLIDE_MS_MODES:
        # Always D4 TTA; 512 px windows (the training crop of the ens_w7 base members).
        gen = predict_slide_ms(model, data_root, split, device, crop=PATCH, scales=SLIDE_MS_MODES[mode],
                               batch_size=max(1, batch_size // 2), max_rois=2 if limit else None)
    elif "slide" in mode:
        # Windows of at least 1024 model pixels; at data.scale s they cover 1024 / s native pixels.
        crop = int(round(max(cfg["data"]["crop"], 1024) / cfg["data"].get("scale", 1.0)))
        gen = predict_slide(model, data_root, split, device, crop=crop, tta=tta,
                            batch_size=max(1, batch_size // 2), max_rois=2 if limit else None)
    elif view_scale(mode) is not None:
        gen = predict_context(model, data_root, split, device, view_scale(mode), tta=tta,
                              batch_size=batch_size, limit=limit)
    else:
        gen = predict_patches(model, data_root, split, device, tta=tta, batch_size=batch_size)
    for start, p in gen:
        out[start:start + p.shape[0]] = p
        if limit and start + p.shape[0] >= limit:
            break
    return out.numpy()


# --- Scoring ---------------------------------------------------------------------

def load_masks(data_root, split):
    ds = PatchDataset(data_root, split, augment=False)
    if ds.use_cache:
        return np.load(ds.cache_mask, mmap_mode="r"), ds
    return np.stack([ds.load(i)[1] for i in range(len(ds))]), ds


def per_patch_cm(pred, masks, chunk=64):
    """pred, masks: (N, H, W) uint8 arrays. Returns (N, C, C) int64."""
    out = []
    for i in range(0, len(pred), chunk):
        p = torch.from_numpy(np.asarray(pred[i:i + chunk]).astype(np.int64))
        m = torch.from_numpy(np.asarray(masks[i:i + chunk]).astype(np.int64))
        out.append(batch_confusion(p, m))
    return torch.cat(out).numpy()


def report(cms, data_root, split, n_boot=1000, seed=0):
    """Overall, per-source and patient-bootstrap metrics from per-patch confusion matrices."""
    ds = PatchDataset(data_root, split, augment=False)
    res = {k: v for k, v in metrics_from_cm(cms.sum(0)).items()}
    res["per_source"] = {}
    sources = np.array(ds.sources)
    for s in sorted(set(ds.sources)):
        m = metrics_from_cm(cms[sources == s].sum(0))
        m.pop("confusion_matrix")
        res["per_source"][s] = m
    patients = np.array(ds.patients)
    uniq = sorted(set(ds.patients))
    per_pat = np.stack([cms[patients == p].sum(0) for p in uniq])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        m = metrics_from_cm(per_pat[pick].sum(0))
        boot.append([m["mIoU"]] + [m[f"IoU_{c}"] for c in range(NUM_CLASSES)])
    boot = np.array(boot)
    keys = ["mIoU"] + [f"IoU_{c}" for c in range(NUM_CLASSES)]
    res["bootstrap_95ci"] = {k: [float(np.percentile(boot[:, i], 2.5)), float(np.percentile(boot[:, i], 97.5))]
                             for i, k in enumerate(keys)}
    res["n_patients"] = len(uniq)
    return res


def write_pngs(pred, data_root, split, out_dir):
    """Write 512x512 single-channel PNGs. Pixels outside the provided valid mask are 255."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = read_ids(data_root, split)
    vdir = Path(data_root) / "patches" / split / "valid_masks"
    for i, pid in enumerate(ids):
        p = np.asarray(pred[i]).astype(np.uint8).copy()
        vpath = vdir / f"{pid}.png"
        if vpath.exists():
            p[np.asarray(Image.open(vpath)) == 0] = IGNORE_INDEX
        Image.fromarray(p, mode="L").save(out_dir / f"{pid}.png")
