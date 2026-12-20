"""Stitch saved patch predictions back into full ROIs and draw comparison figures.

The course asks for predictions to be shown on whole ROIs, next to the image and the ground
truth. This script places the saved 512x512 patch PNGs (scripts/predict.py --save-png,
scripts/ensemble.py apply) at their manifest coordinates, checks the stitching against the
provided full-ROI files, and writes, under --out:

    pred/<name>/<roi_id>.png  full-ROI single-channel prediction. Valid pixels hold 0/1/2/3;
                              everything else is 255 (outside the annotated region, grid cells
                              without a patch, padding).
    figures/<roi_id>.jpg      image | ground truth | each prediction | errors of the first one
    summary.csv               one row per ROI: source, size, ground-truth class shares, and the
                              per-class IoU, mIoU and pixel accuracy of every prediction
    check.json                stitching checks and pooled scores

Per-ROI mIoU leaves out classes absent from both the truth and the prediction, as
src/evaluation.unit_scores does, so its mean over ROIs is the "per-ROI mIoU" of evaluate.py.
The pooled mIoU in check.json must equal evaluate.py's for the same predictions.

It only reads saved predictions and never runs a model, so it does not count as a Test run.

Usage:
    python scripts/stitch_rois.py --split validation \\
        --pred ens_w4=outputs/final/pred_validation \\
        --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_validation_plain \\
        --out outputs/final/rois_validation
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import C, class_scores, nanmean, stitch  # noqa: E402

IGNORE = 255
CLASS_NAMES = ["Other", "Invasive", "In situ", "Normal gland"]
# Same colours as the docs and deck figures.
COLORS = {0: (166, 166, 160), 1: (224, 72, 72), 2: (42, 122, 216), 3: (0, 128, 0), IGNORE: (38, 38, 38)}
ERROR = (255, 0, 200)
BACKGROUND = (251, 250, 247)
TEXT = (30, 30, 30)
MUTED = (110, 110, 110)


def read_png(path):
    return np.asarray(Image.open(path))


def colorize(lab):
    out = np.empty(lab.shape + (3,), np.uint8)
    out[:] = COLORS[IGNORE]
    for k in range(C):
        out[lab == k] = COLORS[k]
    return out


def confusion(gt, pred):
    """4x4 confusion matrix over valid pixels; also how many valid pixels have no 0-3 prediction."""
    valid = gt != IGNORE
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)
    ok = p < C
    cm = np.bincount(g[ok] * C + p[ok], minlength=C * C).reshape(C, C)
    return cm, int((~ok).sum())


def scores(cm):
    iou = class_scores(cm)["iou"]
    total = cm.sum()
    return {"mIoU": nanmean(iou), "iou": iou, "acc": float(np.trace(cm) / total) if total else float("nan")}


# --- figure --------------------------------------------------------------------------

def load_font(size, path=None):
    candidates = [path] if path else []
    try:
        import matplotlib
        candidates.append(str(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"))
    except ImportError:
        pass
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def resize_fraction(mask, size):
    """Share of True pixels under each output pixel (box filter), in [0, 1]."""
    im = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BOX)
    return np.asarray(im, np.float32) / 255.0


def error_panel(img, gt, pred, size):
    """Light grey tissue, wrong pixels in magenta (blended by their share), ignored pixels dark."""
    grey = Image.fromarray(img).convert("L").resize(size, Image.BOX)
    base = np.asarray(grey, np.float32) * 0.35 + 255 * 0.65
    out = np.repeat(base[..., None], 3, axis=2)
    valid = gt != IGNORE
    wrong = resize_fraction(valid & (pred != gt), size)[..., None]
    out = out * (1 - np.minimum(1, 2 * wrong)) + np.array(ERROR, np.float32) * np.minimum(1, 2 * wrong)
    out[resize_fraction(~valid, size) > 0.5] = COLORS[IGNORE]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def draw_figure(img, gt, preds, results, main, meta, panel, font_path=None):
    H, W = gt.shape
    s = min(1.0, panel / max(H, W))
    size = (max(1, round(W * s)), max(1, round(H * s)))

    def lab(a):
        return Image.fromarray(colorize(a)).resize(size, Image.NEAREST)

    valid = gt != IGNORE
    nvalid = max(1, int(valid.sum()))
    present = [f"{CLASS_NAMES[k]} {100 * (gt == k).sum() / nvalid:.0f}%" for k in range(C) if (gt == k).any()]
    tiles = [(("Image", f"{W} x {H} px"), Image.fromarray(img).resize(size, Image.LANCZOS)),
             (("Ground truth", ", ".join(present)), lab(gt))]
    for name, p in preds.items():
        r = results[name]
        iou = ", ".join(f"{CLASS_NAMES[k]} {r['iou'][k]:.2f}" for k in range(C) if not np.isnan(r["iou"][k]))
        tiles.append(((f"{name}: mIoU {r['mIoU']:.3f}", iou), lab(p)))
    wrong = int((valid & (preds[main] != gt)).sum())
    tiles.append(((f"Errors of {main}", f"{100 * wrong / nvalid:.1f}% of valid pixels wrong"),
                  error_panel(img, gt, preds[main], size)))

    fs = max(15, round(panel * 0.024))
    font, small = load_font(fs + 2, font_path), load_font(fs - 2, font_path)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    pad, gap = fs, fs
    cols = [max(size[0], int(measure.textlength(t[0], font=font)), int(measure.textlength(t[1], font=small)))
            for t, _ in tiles]
    header = f"{meta['roi_id']}  |  {meta['split']}  |  {meta['source']}  |  {meta['patient_id']}"
    legend = [(COLORS[k], CLASS_NAMES[k]) for k in range(C)] + [(COLORS[IGNORE], "Ignored (255)"),
                                                                 (ERROR, "Error")]
    sw = fs
    legend_w = sum(sw + 6 + int(measure.textlength(t, font=small)) + 2 * fs for _, t in legend)
    width = max(2 * pad + sum(cols) + gap * (len(cols) - 1), 2 * pad + legend_w,
                2 * pad + int(measure.textlength(header, font=font)))
    head_h, title_h, legend_h = fs + 2 + fs, 2 * fs + 12, fs + 2 * pad
    height = pad + head_h + title_h + size[1] + legend_h
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    d = ImageDraw.Draw(canvas)
    d.text((pad, pad), header, fill=TEXT, font=font)
    y = pad + head_h
    x = pad
    for (t1, t2), im in tiles:
        d.text((x, y), t1, fill=TEXT, font=font)
        d.text((x, y + fs + 6), t2, fill=MUTED, font=small)
        canvas.paste(im, (x, y + title_h))
        x += cols.pop(0) + gap
    y += title_h + size[1] + pad // 2
    x = pad
    for color, t in legend:
        d.rectangle([x, y, x + sw, y + sw], fill=color, outline=(90, 90, 90))
        d.text((x + sw + 6, y), t, fill=TEXT, font=small)
        x += sw + 6 + int(measure.textlength(t, font=small)) + 2 * fs
    return canvas


# --- per ROI -------------------------------------------------------------------------

def process(task):
    data, roi, patches, preds, out, opts = task
    rid, H, W = roi["roi_id"], int(roi["height"]), int(roi["width"])
    coords = [(int(p["y"]), int(p["x"]), int(p["crop_height"]), int(p["crop_width"])) for p in patches]

    gt = read_png(data / roi["mask_path"])
    valid_roi = read_png(data / roi["valid_mask_path"])
    img = read_png(data / roi["image_path"])
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]

    gt_st = stitch([read_png(data / p["mask_path"]) for p in patches], coords, H, W)
    covered = stitch([np.ones((512, 512), np.uint8) for _ in patches], coords, H, W, fill=0).astype(bool)
    img_st = np.zeros_like(img)
    for p, (y, x, h, w) in zip(patches, coords):
        h, w = min(h, H - y), min(w, W - x)
        img_st[y:y + h, x:x + w] = read_png(data / p["image_path"])[:h, :w, :3]
    check = {"roi_id": rid, "gt_equal": bool(np.array_equal(gt_st, gt)),
             "valid_equal": bool(np.array_equal(valid_roi.astype(bool), gt != IGNORE)),
             "image_equal_where_covered": bool(np.array_equal(img_st[covered], img[covered])),
             "valid_outside_patches": int(((gt != IGNORE) & ~covered).sum())}

    row = {"roi_id": rid, "patient_id": roi["patient_id"], "source": roi["source"], "width": W, "height": H,
           "valid_px": int((gt != IGNORE).sum()), "patches": len(patches)}
    nvalid = max(1, row["valid_px"])
    for k in range(C):
        row[f"gt_share_{k}"] = round(float((gt == k).sum() / nvalid), 5)

    stitched, results, cms = {}, {}, {}
    for name, pdir in preds:
        p = stitch([read_png(Path(pdir) / f"{q['patch_id']}.png") for q in patches], coords, H, W)
        check[f"{name}_changed_by_mask"] = int(((gt == IGNORE) & (p != IGNORE)).sum())
        p[gt == IGNORE] = IGNORE
        cm, missing = confusion(gt, p)
        check[f"{name}_valid_without_prediction"] = missing
        r = scores(cm)
        stitched[name], results[name], cms[name] = p, r, cm
        row[f"{name}_mIoU"] = None if np.isnan(r["mIoU"]) else round(float(r["mIoU"]), 4)
        for k in range(C):
            row[f"{name}_IoU_{k}"] = None if np.isnan(r["iou"][k]) else round(float(r["iou"][k]), 4)
        row[f"{name}_acc"] = round(r["acc"], 4)
        dst = out / "pred" / name
        dst.mkdir(parents=True, exist_ok=True)
        Image.fromarray(p).save(dst / f"{rid}.png")

    if not opts["no_figures"]:
        meta = {"roi_id": rid, "split": roi["split"], "source": roi["source"], "patient_id": roi["patient_id"]}
        fig = draw_figure(img, gt, stitched, results, preds[0][0], meta, opts["panel"], opts["font"])
        (out / "figures").mkdir(parents=True, exist_ok=True)
        fig.save(out / "figures" / f"{rid}.jpg", quality=opts["quality"])
    return row, check, {k: v.tolist() for k, v in cms.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "TIGER_4class_student"))
    ap.add_argument("--split", required=True, choices=["train", "validation", "test"])
    ap.add_argument("--pred", action="append", required=True, metavar="NAME=DIR",
                    help="a folder of <patch_id>.png predictions; repeat to compare (the first gets the error panel)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rois", nargs="*", help="only these ROI ids")
    ap.add_argument("--panel", type=int, default=800, help="longest side of each panel, in pixels")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--font", help="TrueType font for the figure text (default: matplotlib's DejaVu Sans)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    preds = []
    for item in args.pred:
        name, _, pdir = item.partition("=")
        if not pdir or not Path(pdir).is_dir():
            sys.exit(f"--pred {item}: expected NAME=DIR with an existing folder")
        preds.append((name, pdir))

    pm = pd.read_csv(data / "patch_manifest.csv", encoding="utf-8-sig")
    pm = pm[pm["split"] == args.split]
    rm = pd.read_csv(data / "roi_manifest.csv", encoding="utf-8-sig")
    rm = rm[rm["split"] == args.split].set_index("roi_id", drop=False)
    roi_ids = [line.strip() for line in (data / f"{args.split}_roi_ids.txt").read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
    if args.rois:
        roi_ids = [r for r in roi_ids if r in set(args.rois)]

    for name, pdir in preds:
        missing = [pid for pid in pm["patch_id"] if not (Path(pdir) / f"{pid}.png").exists()]
        if missing and not args.rois:
            sys.exit(f"{name}: {len(missing)} of {len(pm)} patch predictions missing in {pdir}, e.g. {missing[0]}")

    groups = {rid: g.to_dict("records") for rid, g in pm.groupby("roi_id")}
    opts = {"panel": args.panel, "quality": args.quality, "font": args.font, "no_figures": args.no_figures}
    tasks = [(data, rm.loc[rid].to_dict(), groups.get(rid, []), preds, out, opts) for rid in roi_ids]
    out.mkdir(parents=True, exist_ok=True)

    rows, checks, cms = [], [], {name: [] for name, _ in preds}
    with Pool(args.workers) as pool:
        for i, (row, check, cm) in enumerate(pool.imap(process, tasks), 1):
            rows.append(row)
            checks.append(check)
            for name in cms:
                cms[name].append(np.array(cm[name]))
            print(f"[{i}/{len(tasks)}] {row['roi_id']} {row['source']} "
                  + " ".join(f"{n}={row[f'{n}_mIoU']}" for n, _ in preds), flush=True)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    report = {"split": args.split, "rois": len(rows), "patches": int(sum(r["patches"] for r in rows)),
              "predictions": dict(preds),
              "gt_equal_rois": sum(c["gt_equal"] for c in checks),
              "valid_equal_rois": sum(c["valid_equal"] for c in checks),
              "image_equal_rois": sum(c["image_equal_where_covered"] for c in checks),
              "valid_pixels_outside_patches": sum(c["valid_outside_patches"] for c in checks),
              "problems": [c for c in checks if not (c["gt_equal"] and c["valid_equal"]
                                                     and c["image_equal_where_covered"])],
              "scores": {}}
    for name, _ in preds:
        pooled = scores(np.sum(cms[name], axis=0))
        roi_miou = [r[f"{name}_mIoU"] for r in rows if r[f"{name}_mIoU"] is not None]
        report["scores"][name] = {
            "pooled_mIoU": round(float(pooled["mIoU"]), 4),
            "pooled_IoU": [None if np.isnan(v) else round(float(v), 4) for v in pooled["iou"]],
            "pixel_acc": round(pooled["acc"], 4),
            "roi_mIoU_mean": round(float(np.mean(roi_miou)), 4) if roi_miou else None,
            "valid_without_prediction": sum(c[f"{name}_valid_without_prediction"] for c in checks),
            "pixels_masked_to_255": sum(c[f"{name}_changed_by_mask"] for c in checks)}
    (out / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=2))
    if report["problems"]:
        print(f"WARNING: {len(report['problems'])} ROIs failed a stitching check; see check.json")


if __name__ == "__main__":
    main()
