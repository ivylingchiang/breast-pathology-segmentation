"""Failure cases of DualPFM-ISE (ens_w7) on Test for the report: docs/figures/ens_w7/06_failures_test.jpg.

Cuts the panels out of the stitched-ROI figures that scripts/stitch_rois.py wrote (predictions ens_w7, ens_w6,
control_sd42, in that order; roi_figs/ is not in git, see README.md). Scores are read from
../out/rois_test/summary.csv. Runs no model.

    python make_failures.py --roi-figs DIR [--out FILE]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--roi-figs", default=os.path.join(HERE, "roi_figs"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "..", "docs", "figures", "ens_w7", "06_failures_test.jpg"))
a = ap.parse_args()

ROIS = ["roi_0281", "roi_0251"]
# Panels of a stitch_rois.py figure: image, truth, ens_w7, ens_w6, control_sd42, errors of ens_w7.
X0, PITCH, WIDTH, Y0 = 19, 818.8, 800, 109
PANELS = [(0, "H&E image"), (1, "Ground truth"), (2, "DualPFM-ISE"), (4, "Baseline (seed 42)"), (5, "Errors of DualPFM-ISE")]
CLASSES = [("Other", "#a4a49c"), ("Invasive", "#e04848"), ("In situ", "#2a78d6"), ("Normal gland", "#008300"), ("Error", "#ff00c8")]

with open(os.path.join(HERE, "..", "out", "rois_test", "summary.csv"), encoding="utf-8") as f:
    summary = {r["roi_id"]: r for r in csv.DictReader(f)}


def panels(rid):
    im = np.asarray(Image.open(os.path.join(a.roi_figs, "test", rid + ".jpg")).convert("RGB"))
    s = summary[rid]
    h = round(WIDTH * int(s["height"]) / int(s["width"]))
    xs = [round(X0 + PITCH * k) for k, _ in PANELS]
    return [im[Y0 + 2:Y0 + h - 2, x + 2:x + WIDTH - 2] for x in xs]


rows = [panels(r) for r in ROIS]
ratios = [p[0].shape[0] / p[0].shape[1] for p in rows]
W = 12.0
cell = W / len(PANELS)
fig, axes = plt.subplots(len(ROIS), len(PANELS), figsize=(W, cell * sum(ratios) + 1.35), dpi=200,
                         gridspec_kw={"height_ratios": ratios, "wspace": 0.04, "hspace": 0.24})
for i, (rid, ps) in enumerate(zip(ROIS, rows)):
    s = summary[rid]
    for j, ((k, title), p) in enumerate(zip(PANELS, ps)):
        ax = axes[i, j]
        ax.imshow(p, aspect="auto")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(title, fontsize=11, pad=6, fontweight="bold")
        note = {0: f"{rid} ({s['source']}), {s['width']} x {s['height']} px", 2: f"ROI mIoU {float(s['ens_w7_mIoU']):.3f}",
                4: f"ROI mIoU {float(s['control_sd42_mIoU']):.3f}", 5: f"{1 - float(s['ens_w7_acc']):.1%} of valid pixels wrong"}.get(k)
        if note:
            ax.set_xlabel(note, fontsize=9, labelpad=4)
fig.legend(handles=[Patch(color=c, label=n) for n, c in CLASSES], loc="lower center", ncol=len(CLASSES), frameon=False, fontsize=10)
fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.12)
fig.savefig(a.out, pil_kwargs={"quality": 90})
print("wrote", os.path.normpath(a.out))
