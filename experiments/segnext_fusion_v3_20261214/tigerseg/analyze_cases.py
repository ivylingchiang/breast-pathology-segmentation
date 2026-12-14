"""Audit saved Validation ROI predictions on CPU; never train or inspect Test."""
import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CLASS_NAMES, manifest, project_path, write_json
from .metrics import summarize
from .visualize import save_comparison


def matrix(truth, prediction, selected=None):
    valid = truth != 255
    if selected is not None:
        valid &= selected
    if not np.isin(prediction[valid], [0, 1, 2, 3]).all():
        raise ValueError("Missing/invalid predictions in valid annotation")
    return np.bincount(truth[valid].astype(np.int64) * 4 + prediction[valid], minlength=16).reshape(4, 4)


def label_boundary_band(truth, radius=16):
    """Square dilation of four-neighbor GT transitions, including ignore/ROI edges."""
    boundary = np.zeros(truth.shape, dtype=bool)
    boundary[1:] |= truth[1:] != truth[:-1]
    boundary[:-1] |= truth[1:] != truth[:-1]
    boundary[:, 1:] |= truth[:, 1:] != truth[:, :-1]
    boundary[:, :-1] |= truth[:, 1:] != truth[:, :-1]
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    if radius == 0:
        return boundary
    padded = np.pad(boundary, radius)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    k = radius * 2 + 1
    counts = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    return counts > 0


def seam_band(shape, radius=16, stride=512):
    """Within radius of internal tiling lines; outer ROI edges are excluded."""
    def axis(length):
        positions = np.arange(length)
        result = np.zeros(length, dtype=bool)
        for line in range(stride, length, stride):
            result |= np.abs(positions - line) <= radius
        return result
    return axis(shape[0])[:, None] | axis(shape[1])[None, :]


def describe(cm):
    result = summarize(cm)
    for c, name in enumerate(CLASS_NAMES):
        tp, actual, predicted = int(cm[c, c]), int(cm[c].sum()), int(cm[:, c].sum())
        result["per_class"][name].update(
            predicted_pixels=predicted, false_negative_pixels=actual - tp,
            false_positive_pixels=predicted - tp,
            recall=tp / actual if actual else None,
            precision=tp / predicted if predicted else None,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/R_segnext_small")
    parser.add_argument("--output", default="output/segnext_case_analysis_20261207")
    args = parser.parse_args()
    run, output = project_path(args.run), project_path(args.output)
    if output.exists():
        parser.error("Choose a fresh output directory")
    config = json.loads((run / "config.json").read_text())
    base, rois = manifest(config["data_root"], "roi", "validation")
    _, patches = manifest(config["data_root"], split="validation")
    by_roi = defaultdict(list)
    for patch in patches:
        by_roi[patch["roi_id"]].append(patch)
    stored = json.loads((run / "evaluation/validation/metrics.json").read_text())
    output.mkdir(parents=True)
    total = np.zeros((4, 4), dtype=np.int64)
    grouped = defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))
    cases, patch_cases = [], []
    for row in rois:
        rid = row["roi_id"]
        with Image.open(base / row["mask_path"]) as source:
            truth = np.array(source)
        with Image.open(base / row["valid_mask_path"]) as source:
            truth[np.array(source) != 1] = 255
        with Image.open(run / "evaluation/validation/rois" / f"{rid}.png") as source:
            prediction = np.array(source)
        cm = matrix(truth, prediction)
        total += cm
        grouped["source:" + row["source"]] += cm
        grouped["patient:" + row["patient_id"]] += cm
        boundary = label_boundary_band(truth)
        seam = seam_band(truth.shape)
        for name, selected in [("boundary16", boundary), ("interior16", ~boundary),
                               ("seam16", seam), ("nonseam16", ~seam),
                               ("seam16_interior16", seam & ~boundary), ("nonseam16_interior16", ~seam & ~boundary)]:
            grouped[name] += matrix(truth, prediction, selected)
        details = dict(roi_id=rid, patient_id=row["patient_id"], source=row["source"],
                       width=int(row["width"]), height=int(row["height"]), mpp=float(row["mpp_x"]), **describe(cm))
        cases.append(details)
        for patch in by_roi[rid]:
            x, y, w, h = [int(patch[k]) for k in ["x", "y", "crop_width", "crop_height"]]
            target, pred = truth[y:y+h, x:x+w], prediction[y:y+h, x:x+w]
            pcm = matrix(target, pred)
            valid_count = int(pcm.sum())
            share = float(pcm[2].sum() / valid_count) if valid_count else 0
            if pcm[2].sum():
                bucket = "lt1pct" if share < 0.01 else ("1to10pct" if share < 0.1 else "ge10pct")
                grouped["in_situ_patch_share:" + bucket] += pcm
            patch_cases.append(dict(patch_id=patch["patch_id"], roi_id=rid, patient_id=row["patient_id"],
                                    x=x, y=y, width=w, height=h, **describe(pcm)))
        with Image.open(base / row["image_path"]) as source:
            image = source.convert("RGB")
            save_comparison(image, truth, prediction, output / "cases" / f"{rid}.png",
                            f"{rid} | {row['patient_id']} | {row['source']} | mIoU={details['miou']:.4f}")
        print(f"{rid}: mIoU={details['miou']:.4f}", flush=True)
    if not np.array_equal(total, np.asarray(stored["confusion_matrix"])):
        raise RuntimeError("Saved ROI masks disagree with original evaluation")
    write_json(output / "analysis.json", dict(
        split="validation", run=str(run), checkpoint_sha256=stored["checkpoint_sha256"],
        boundary_definition="Within 16 px (square neighborhood) of GT transition, ignore transition or ROI edge",
        seam_definition="Within 16 px of internal 512px tiling lines; observational, not causal",
        overall=describe(total), cases=cases, groups={k: describe(v) for k, v in grouped.items()},
        patches=patch_cases,
    ))
    fields = ["roi_id", "patient_id", "source", "miou", "pixel_accuracy", "valid_pixels"]
    for c in range(4):
        fields += [f"iou_{c}", f"recall_{c}", f"precision_{c}", f"truth_{c}", f"predicted_{c}"]
    fields += ["situ_to_invasive", "situ_to_other", "other_to_invasive", "normal_false_positive"]
    with (output / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(cases, key=lambda r: r["miou"]):
            flat = {k: row[k] for k in fields[:5]}
            flat["valid_pixels"] = sum(sum(r) for r in row["confusion_matrix"])
            for c, name in enumerate(CLASS_NAMES):
                m = row["per_class"][name]
                flat.update({f"iou_{c}": m["iou"], f"recall_{c}": m["recall"], f"precision_{c}": m["precision"],
                             f"truth_{c}": m["true_pixels"], f"predicted_{c}": m["predicted_pixels"]})
            cm = row["confusion_matrix"]
            flat.update(situ_to_invasive=cm[2][1], situ_to_other=cm[2][0], other_to_invasive=cm[0][1],
                        normal_false_positive=row["per_class"]["normal_glands"]["false_positive_pixels"])
            writer.writerow(flat)
    def pct(value):
        return "—" if value is None else f"{value * 100:.2f}%"
    blocks = []
    for row in sorted(cases, key=lambda r: r["miou"]):
        rid = row["roi_id"]
        columns = "".join(f"<td>{pct(row['per_class'][name]['iou'])}</td>" for name in CLASS_NAMES)
        blocks.append(f'<section id="{rid}"><h2>{rid} / {row["patient_id"]} / {html.escape(row["source"])}</h2>'
                      f'<p>mIoU {pct(row["miou"])}; valid pixels {sum(sum(r) for r in row["confusion_matrix"]):,}</p>'
                      '<table><tr><th>Other IoU</th><th>Invasive IoU</th><th>In situ IoU</th><th>Normal glands IoU</th></tr>'
                      f'<tr>{columns}</tr></table><a href="cases/{rid}.png"><img loading="lazy" src="cases/{rid}.png"></a></section>')
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>SegNeXt-S Validation case audit</title>'
        '<style>body{font:16px sans-serif;margin:30px;background:#f4f6f8}section{background:white;padding:20px;margin:20px 0}img{max-width:100%}td,th{padding:8px;text-align:left}h1{font-size:26px}</style>'
        '<h1>SegNeXt-S: 46 Validation ROI cases</h1><p>Sorted by per-ROI mIoU. Gray=other; red=invasive; blue=in situ; green=normal; dark=ignore. '
        'An absent class has null IoU only if both truth and prediction are empty. ROI scores are not averaged to produce global mIoU.</p>'
        + ''.join(blocks))
    print(f"Analysis: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
