"""Kevin's v3 ensemble (Release v3-ensemble-probs) -> one prediction PNG per patch, in our file names.

argmax of v3's own float16 probabilities (no rounding, as in K1 "v3 alone").
Pixels that are 255 in our own prediction PNGs (padding) are set to 255 here too, so both
models have the same invalid area in the stitched figures; evaluation ignores them anyway (GT 255).
Reads ~/k123/v3 and outputs/final/pred_<split> only; writes ~/final_cmp/v3/pred_<split>/.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HOME = Path.home()
K = HOME / "k123" / "v3"
OURS = HOME / "ML2026-Pathology-Segmentation" / "outputs" / "final"
OUT = HOME / "final_cmp" / "v3"

for split in ("validation", "test"):
    meta = json.loads((K / f"N_final_v3_ensemble_{split}_patch_ids.json").read_text())
    assert meta["class_order"] == ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]
    ids = meta["patch_ids"]
    ours = sorted(p.stem for p in (OURS / f"pred_{split}").glob("*.png"))
    assert sorted(ids) == ours, f"{split}: patch ids differ from ours"
    v = np.load(K / meta["npy_file"], mmap_mode="r")
    d = OUT / f"pred_{split}"
    d.mkdir(parents=True, exist_ok=True)
    n255 = 0
    hist = np.zeros(4, np.int64)
    for i, pid in enumerate(ids):
        pred = np.asarray(v[i]).argmax(0).astype(np.uint8)
        ref = np.asarray(Image.open(OURS / f"pred_{split}" / f"{pid}.png"))
        pad = ref == 255
        n255 += int(pad.sum())
        pred[pad] = 255
        hist += np.bincount(pred[~pad].ravel(), minlength=4)[:4]
        Image.fromarray(pred).save(d / f"{pid}.png")
    print(f"{split}: {len(ids)} PNGs, {n255} px set to 255 (255 in ours), class px {hist.tolist()}", flush=True)
