"""Decode the PNG dataset once into uint8 .npy files for fast loading.

Usage:
    python scripts/cache_data.py [--data data/TIGER_4class_student] [--no-rois]

Writes to data/cache/:
    {split}_images.npy   (N, 512, 512, 3) uint8, in {split}_patch_ids.txt order
    {split}_masks.npy    (N, 512, 512) uint8, values {0, 1, 2, 3, 255}
    rois/{split}/{roi_id}_img.npy, {roi_id}_mask.npy
    roi_index_{split}.pkl  (crop-centre index used by RoiCropDataset)

Safe to rerun: existing files are skipped unless --force is given.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_roi_index, cache_dir, read_ids, roi_paths  # noqa: E402

SPLITS = ["train", "validation", "test"]


def load_pair(root, pid):
    image = np.asarray(Image.open(root / "images" / f"{pid}.png").convert("RGB"))
    mask = np.asarray(Image.open(root / "masks" / f"{pid}.png"))
    return image, mask


def cache_patches(data_root, split, force):
    out = cache_dir(data_root)
    ipath, mpath = out / f"{split}_images.npy", out / f"{split}_masks.npy"
    if ipath.exists() and mpath.exists() and not force:
        print(f"[patches/{split}] exists, skipped")
        return
    ids = read_ids(data_root, split)
    root = Path(data_root) / "patches" / split
    images = np.lib.format.open_memmap(ipath.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                       shape=(len(ids), 512, 512, 3))
    masks = np.lib.format.open_memmap(mpath.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                      shape=(len(ids), 512, 512))
    with ThreadPoolExecutor(8) as ex:
        for i, (img, msk) in enumerate(ex.map(lambda p: load_pair(root, p), ids)):
            assert img.shape == (512, 512, 3) and msk.shape == (512, 512), ids[i]
            images[i], masks[i] = img, msk
    images.flush()
    masks.flush()
    del images, masks
    ipath.with_suffix(".tmp.npy").rename(ipath)
    mpath.with_suffix(".tmp.npy").rename(mpath)
    vals = np.unique(np.load(mpath, mmap_mode="r")[::7])
    assert set(vals.tolist()) <= {0, 1, 2, 3, 255}, vals
    print(f"[patches/{split}] {len(ids)} patches cached")


def cache_rois(data_root, split, force):
    ids = read_ids(data_root, split, kind="roi")
    root = Path(data_root) / "rois" / split

    def one(rid):
        ipath, mpath = roi_paths(data_root, split, rid)
        if ipath.exists() and mpath.exists() and not force:
            return
        ipath.parent.mkdir(parents=True, exist_ok=True)
        img, msk = load_pair(root, rid)
        np.save(ipath, img)
        np.save(mpath, msk)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, ids))
    if split == "train":
        idx_path = cache_dir(data_root) / f"roi_index_{split}.pkl"
        if force and idx_path.exists():
            idx_path.unlink()
        build_roi_index(data_root, split)
    print(f"[rois/{split}] {len(ids)} ROIs cached")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "TIGER_4class_student"))
    parser.add_argument("--no-rois", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cache_dir(args.data).mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        cache_patches(args.data, split, args.force)
        if not args.no_rois:
            cache_rois(args.data, split, args.force)


if __name__ == "__main__":
    main()
