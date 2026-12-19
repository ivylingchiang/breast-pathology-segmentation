"""Per-source and per-patient confusion matrices of saved patch predictions (CPU only).

Run on the GPU machine from the repository root:

    .venv/bin/python results/branches/source_cm.py outputs/final outputs/final_ens_w4 > source_cm.json

Test is read only from predictions that already exist (no model is run).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate import DATA_ROOT, load_masks  # noqa: E402
from src.data import load_manifest, read_ids  # noqa: E402


def cm_of(pred, gt):
    v = gt != 255
    return np.bincount(gt[v].astype(np.int64) * 4 + pred[v], minlength=16).reshape(4, 4)


out = {}
for split in ("validation", "test"):
    ids = read_ids(DATA_ROOT, split)
    man = load_manifest(str(DATA_ROOT)).set_index("patch_id").loc[ids].reset_index()
    masks = load_masks(split, ids)
    out[split] = {}
    for src in sys.argv[1:]:
        d = Path(src) / f"pred_{split}"
        per_src, per_pat = {}, {}
        for i, pid in enumerate(ids):
            cm = cm_of(np.asarray(Image.open(d / f"{pid}.png")), np.asarray(masks[i]))
            s, p = man.at[i, "source"], man.at[i, "patient_id"]
            per_src[s] = per_src.get(s, 0) + cm
            per_pat[p] = per_pat.get(p, 0) + cm
        out[split][src] = {"per_source": {k: v.tolist() for k, v in sorted(per_src.items())},
                           "per_patient": {k: v.tolist() for k, v in sorted(per_pat.items())},
                           "patient_source": {p: man.loc[man.patient_id == p, "source"].iloc[0] for p in per_pat}}
json.dump(out, sys.stdout)
