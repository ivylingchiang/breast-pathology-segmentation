"""Pooled scores when each data source (TCGA, RUMC, JB) takes its prediction from ens_w6 or from the
exp/segnext-fusion v3 ensemble. Exact: the pooled confusion matrix is the sum of the per-source ones.

    python route_by_source.py source_cm_ens_w6.json v3_validation.json v3_test.json
"""
import itertools
import json
import sys

import numpy as np

ours = json.load(open(sys.argv[1]))
v3 = {"validation": json.load(open(sys.argv[2])), "test": json.load(open(sys.argv[3]))}
SRC = ["JB", "RUMC", "TCGA"]


def miou(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    return iou.mean(), iou


for split in ("validation", "test"):
    w6 = {s: np.array(c) for s, c in ours[split]["/home/ivy/ML2026-Pathology-Segmentation/outputs/final"]["per_source"].items()}
    w4 = {s: np.array(c) for s, c in ours[split]["/home/ivy/ML2026-Pathology-Segmentation/outputs/final_ens_w4"]["per_source"].items()}
    vv = {s: np.array(v3[split]["by_source"][s]["confusion_matrix"]) for s in SRC}
    for s in SRC:  # same pixels on both sides
        assert (w6[s].sum(1) == vv[s].sum(1)).all(), (split, s, w6[s].sum(1), vv[s].sum(1))
    print(f"\n== {split}: ens_w6 {miou(sum(w6.values()))[0]:.4f}, ens_w4 {miou(sum(w4.values()))[0]:.4f}, "
          f"v3 {miou(sum(vv.values()))[0]:.4f} (its file says {v3[split]['miou']:.4f})")
    print("per source mIoU:", {s: (round(miou(w6[s])[0], 3), round(miou(vv[s])[0], 3)) for s in SRC}, "(ens_w6, v3)")
    for pick in itertools.product(["w6", "v3"], repeat=3):
        cm = sum(w6[s] if p == "w6" else vv[s] for s, p in zip(SRC, pick))
        m, iou = miou(cm)
        print(" ".join(f"{s}={p}" for s, p in zip(SRC, pick)).ljust(26), f"mIoU {m:.4f}", "IoU", np.round(iou, 3))
