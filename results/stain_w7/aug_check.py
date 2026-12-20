"""Look at the wide stain augmentation before training (CPU, Train patches only).

Writes ~/stain_w7/aug_check.jpg: one Train patch per source (rows); columns = original, our `hed` width
(hed_sigma 0.05), then 4 draws at the wide width (hed_sigma 0.35, shift 0.05), all without colour jitter or D4.
Prints the mean absolute pixel change over 200 random Train patches for both widths.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path.insert(0, str(ROOT))
from src.data import PatchDataset  # noqa: E402
from src.transforms import hed_jitter  # noqa: E402

ds = PatchDataset(ROOT / "data" / "TIGER_4class_student", "train")
rng = np.random.default_rng(0)
rows = []
for src in ("TCGA", "RUMC", "JB"):
    cand = [i for i, s in enumerate(ds.sources) if s == src]
    for i in rng.permutation(cand):
        img, mask = ds.load(int(i))
        if (mask[mask != 255] != 0).mean() > 0.3:  # some tissue other than Other
            break
    cells = [img, hed_jitter(img, rng, 0.05, None)] + [hed_jitter(img, rng, 0.35, 0.05) for _ in range(4)]
    rows.append(np.concatenate([np.asarray(Image.fromarray(c).resize((256, 256))) for c in cells], 1))
Image.fromarray(np.concatenate(rows, 0)).save(Path.home() / "stain_w7" / "aug_check.jpg", quality=85)
for sig, beta in ((0.05, None), (0.35, 0.05)):
    d = []
    for i in rng.choice(len(ds), 200, replace=False):
        img, _ = ds.load(int(i))
        d.append(np.abs(hed_jitter(img, rng, sig, beta).astype(np.float32) - img).mean())
    print(f"hed_sigma {sig}, shift {beta if beta is not None else sig}: mean |pixel change| {np.mean(d):.1f} "
          f"(p90 {np.percentile(d, 90):.1f}) of 255")
