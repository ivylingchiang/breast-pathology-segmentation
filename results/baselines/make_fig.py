"""Prediction examples of the three baselines on two Validation ROIs.

Row = one ROI: H&E, ground truth, B1, B2, B3. Each model uses its median-mIoU seed (from the
evaluate.py JSON). Patches are stitched back into the ROI; pixels without a label are white.
Writes results/fig_examples.jpg and results/fig_examples.json. Validation only.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import evaluation as ev  # noqa: E402
import evaluate as E  # noqa: E402

SEEDS = (42, 43, 44)
HOME = str(Path.home())
MODELS = {
    "B1 U-Net": [f"outputs/t1_unet_r0_sd{s}/pred_validation_plain" for s in SEEDS],
    "B2 DeepLabV3+": [f"outputs/t1_dlv3_r0_sd{s}/pred_validation_plain" for s in SEEDS],
    "B3 SegFormer": [f"{HOME}/evalcheck/pred_cpu/t1_sf2_r0_sd{s}/pred_validation_plain" for s in SEEDS],
}
NAMES = ["Other", "Invasive", "In situ", "Normal gland"]
COLORS = np.array([[205, 205, 205], [216, 90, 48], [83, 74, 183], [29, 158, 117]], np.uint8)


def colorize(lbl):
    out = np.full(lbl.shape + (3,), 255, np.uint8)
    for c in range(4):
        out[lbl == c] = COLORS[c]
    return out


def roi_miou(p, g):
    valid = g != 255
    ious = []
    for c in range(4):
        tp = np.sum((p == c) & (g == c) & valid)
        u = np.sum(((p == c) | (g == c)) & valid)
        if u:
            ious.append(tp / u)
    return float(np.mean(ious))


def main():
    ej = json.loads((ROOT / "results/eval_baselines_validation.json").read_text())["sources"]
    seed_of = {}
    for m, srcs in MODELS.items():
        order = sorted(srcs, key=lambda s: ej[s]["mIoU"])
        seed_of[m] = order[1]

    data = E.DATA_ROOT
    ids = E.read_ids(data, "validation")
    man = E.load_manifest(str(data)).set_index("patch_id").loc[ids].reset_index()
    rois = pd.read_csv(data / "roi_manifest.csv", encoding="utf-8-sig")
    rois = rois[rois["split"] == "validation"].copy()
    if len(sys.argv) > 1:
        pick = [rois[rois["roi_id"] == r].iloc[0] for r in sys.argv[1:]]
    else:
        pick = [rois.sort_values("class_2_pixels").iloc[-1], rois.sort_values("class_3_pixels").iloc[-1]]

    fig, axes = plt.subplots(len(pick), 5, figsize=(20, 4.4 * len(pick)))
    info = {"seed_used": seed_of, "rois": []}
    for r, roi in enumerate(pick):
        rid = roi["roi_id"]
        rows = man[man["roi_id"] == rid]
        boxes = rows[["y", "x", "crop_height", "crop_width"]].to_numpy()
        h, w = int(rows["roi_height"].iloc[0]), int(rows["roi_width"].iloc[0])
        gt = ev.stitch([np.asarray(Image.open(data / "patches/validation/masks" / f"{i}.png")) for i in rows["patch_id"]],
                       boxes, h, w)
        img = np.asarray(Image.open(data / roi["image_path"]).convert("RGB"))[:h, :w]
        panels = [("H&E", img, None), ("Ground truth", colorize(gt), None)]
        scores = {}
        for m, src in seed_of.items():
            d = Path(src) if src.startswith("/") else ROOT / src
            p = ev.stitch([np.asarray(Image.open(d / f"{i}.png")) for i in rows["patch_id"]], boxes, h, w)
            p = np.where(gt == 255, 255, p)
            s = roi_miou(p, gt)
            scores[m] = round(s, 3)
            panels.append((f"{m}  (ROI mIoU {s:.2f})", colorize(p), s))
        px = {NAMES[c]: int(roi[f"class_{c}_pixels"]) for c in range(4)}
        info["rois"].append({"roi_id": rid, "source": roi["source"], "patient_id": roi["patient_id"],
                             "size": [w, h], "class_pixels": px, "roi_mIoU": scores})
        for c, (title, arr, _) in enumerate(panels):
            ax = axes[r, c] if len(pick) > 1 else axes[c]
            ax.imshow(arr)
            ax.set_title(title if c else f"{rid} ({roi['source']})  H&E", fontsize=13)
            ax.axis("off")
    handles = [Patch(color=COLORS[c] / 255, label=NAMES[c]) for c in range(4)]
    handles.append(Patch(facecolor="white", edgecolor="0.6", label="Not labelled"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=13, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT / "results/fig_examples.jpg", dpi=90, pil_kwargs={"quality": 88})
    (ROOT / "results/fig_examples.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
