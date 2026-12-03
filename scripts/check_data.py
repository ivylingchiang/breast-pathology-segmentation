"""Sanity checks for augmentation, ROI crops and the class-aware sampler.

Usage:
    python scripts/check_data.py [--out docs/figures/aug_check.png]

Checks (raises AssertionError on failure):
    - augmented masks contain only {0, 1, 2, 3, 255}
    - geometric augmentation keeps image and mask aligned (padding stays 255)
    - class-aware sampling raises the share of rare-class patches to about 38%
Also saves a grid of augmented samples with the mask overlaid.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (IMAGENET_MEAN, IMAGENET_STD, PatchDataset, RoiCropDataset,  # noqa: E402
                      class_aware_weights, load_manifest)

COLORS = np.array([[0, 0, 0], [230, 25, 75], [255, 225, 25], [60, 180, 75]], dtype=np.float32)


def denorm(t):
    return np.clip((t.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN), 0, 1)


def overlay(img, mask):
    out = img.copy()
    for c in range(1, 4):
        m = mask == c
        out[m] = 0.55 * out[m] + 0.45 * COLORS[c] / 255
    out[mask == 255] = 0.5 * out[mask == 255] + 0.5 * np.array([0.3, 0.3, 1.0])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "TIGER_4class_student"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "figures" / "aug_check.png"))
    args = parser.parse_args()
    np.random.seed(0)

    aug = {"d4": True, "hed": True, "color": True, "geo": True, "blur": True}
    patch_ds = PatchDataset(args.data, "train", augment=True, aug_cfg=aug, return_tissue=True)
    roi_ds = RoiCropDataset(args.data, "train", crop=512, mix={"uniform": 0.5, "insitu": 0.25, "normal": 0.25},
                            aug_cfg=aug)

    # Value checks on many samples.
    for ds, n in [(patch_ds, 200), (roi_ds, 200)]:
        for i in np.random.randint(0, len(ds), n):
            s = ds[int(i)]
            vals = set(torch.unique(s["mask"]).tolist())
            assert vals <= {0, 1, 2, 3, 255}, vals
            # padding (tissue == 0) must never carry a class label
            assert (s["mask"][s["tissue"] == 0] == 255).all()
    print("mask values and padding: ok")

    # Sampler share.
    w = class_aware_weights(args.data, patch_ds.ids)
    m = load_manifest(args.data).set_index("patch_id").loc[patch_ds.ids]
    rare = ((m["class_2_pixels"] > 0) | (m["class_3_pixels"] > 0)).to_numpy()
    draws = torch.multinomial(w, 20000, replacement=True).numpy()
    share = rare[draws].mean()
    print(f"rare-class patch share: uniform {rare.mean():.1%}, class-aware {share:.1%}")
    assert 0.3 < share < 0.5

    # ROI crop modes hit the rare classes.
    hits = {"insitu": 0, "normal": 0}
    for mode, c in [("insitu", 2), ("normal", 3)]:
        ds = RoiCropDataset(args.data, "train", crop=512, mix={mode: 1.0})
        hits[mode] = np.mean([(ds[0]["mask"] == c).any().item() for _ in range(100)])
    print(f"ROI crops containing the target class: in situ {hits['insitu']:.0%}, normal {hits['normal']:.0%}")

    # Picture.
    fig, axes = plt.subplots(4, 8, figsize=(24, 12))
    picks = [(patch_ds, i) for i in np.random.randint(0, len(patch_ds), 16)] + [(roi_ds, 0)] * 16
    for ax, (ds, i) in zip(axes.flat, picks):
        s = ds[int(i)]
        ax.imshow(overlay(denorm(s["image"]), s["mask"].numpy()))
        ax.set_title(s["id"][:24], fontsize=7)
        ax.axis("off")
    fig.suptitle("Rows 1-2: grid patches, rows 3-4: ROI crops. Red invasive, yellow in situ, green normal, "
                 "blue ignored (255)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=60, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
