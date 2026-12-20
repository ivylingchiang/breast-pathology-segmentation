"""Test error analysis of the final model (CPU only, from the saved Test predictions).

Confusion matrix (rows: true class, % of row), and per source: ground-truth pixels, predicted pixels
and correct pixels of each class, and the share of the split's pixels of each class.
Run from the repository root:  python test_error_analysis.py [out.json]
"""
import collections
import csv
import json
import sys

import numpy as np
from PIL import Image

R = "data/TIGER_4class_student/"
rows = [r for r in csv.DictReader(open(R + "patch_manifest.csv", encoding="utf-8-sig")) if r["split"] == "test"]
cm = np.zeros((4, 4), dtype=np.int64)
gt, pred, ok = (collections.defaultdict(lambda: np.zeros(4, dtype=np.int64)) for _ in range(3))
pats, rois = collections.defaultdict(set), collections.defaultdict(set)
for r in rows:
    p = np.array(Image.open("outputs/final/pred_test/" + r["patch_id"] + ".png")).astype(np.int64)
    g = np.array(Image.open(R + r["mask_path"])).astype(np.int64)
    v = g != 255
    cm += np.bincount(4 * g[v] + p[v], minlength=16).reshape(4, 4)
    s = r["source"]
    pats[s].add(r["patient_id"])
    rois[s].add(r["roi_id"])
    for c in range(4):
        gt[s][c] += (g == c).sum()
        pred[s][c] += ((p == c) & v).sum()
        ok[s][c] += ((p == c) & (g == c)).sum()
tot = sum(gt.values())
out = {
    "classes": ["Other", "Invasive", "In situ", "Normal gland"],
    "n_patches": len(rows),
    "confusion_pixels": cm.tolist(),
    "confusion_row_pct": np.round(100 * cm / cm.sum(1, keepdims=True), 1).tolist(),
    "per_source": {
        s: {
            "patients": len(pats[s]), "rois": len(rois[s]),
            "gt_px": gt[s].tolist(), "pred_px": pred[s].tolist(), "correct_px": ok[s].tolist(),
            "share_of_split_pct": np.round(100 * gt[s] / tot, 1).tolist(),
            "IoU": [round(float(ok[s][c] / (gt[s][c] + pred[s][c] - ok[s][c])), 4) if gt[s][c] + pred[s][c] else None
                    for c in range(4)],
        }
        for s in sorted(gt)
    },
}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "test_error_analysis.json", "w"), indent=1)
print(json.dumps({"confusion_row_pct": out["confusion_row_pct"],
                  "per_source": {s: {k: v[k] for k in ("share_of_split_pct", "IoU")} for s, v in out["per_source"].items()}}))
