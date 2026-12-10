"""Datasets for the TIGER 4-class patch package.

Each sample is a 512x512 RGB patch and an integer mask with values
{0, 1, 2, 3, 255}. 255 marks ignored pixels and is kept as is.

Samples are dicts:
    image   float tensor (3, H, W), ImageNet-normalised
    mask    int64 tensor (H, W)
    id      patch id (or "<roi_id>@y,x" for ROI crops)
    tissue  uint8 tensor (H, W), 1 = real image content, 0 = padding (optional)
    soft    float tensor (C, H, W) teacher probabilities (optional, KD)

If `scripts/cache_data.py` has been run, images and masks are read from
uint8 .npy memmaps in data/cache/ instead of decoding PNGs.
"""
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
NUM_CLASSES = 4
CLASS_NAMES = ["Other", "Invasive tumor", "In situ", "Normal gland"]
PATCH = 512

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_ids(data_root, split, kind="patch"):
    path = Path(data_root) / f"{split}_{kind}_ids.txt"
    # utf-8-sig drops a BOM if the file has one.
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def cache_dir(data_root):
    return Path(data_root).parent / "cache"


@lru_cache(maxsize=4)
def load_manifest(data_root, kind="patch"):
    return pd.read_csv(Path(data_root) / f"{kind}_manifest.csv", encoding="utf-8-sig")


def class_freq(data_root, split="train"):
    m = load_manifest(str(data_root))
    m = m[m["split"] == split]
    px = np.array([m[f"class_{c}_pixels"].sum() for c in range(NUM_CLASSES)], dtype=np.float64)
    return (px / px.sum()).tolist()


def normalize(image):
    image = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def _rng():
    # Derived from the global NumPy state, which train.py seeds per worker.
    return np.random.default_rng(np.random.randint(0, 2**31 - 1))


def scaled_size(n, scale):
    """Side length in model pixels of n native pixels at data.scale (a multiple of 32)."""
    return max(32, int(round(n * scale / 32)) * 32)


def rescale(image, mask, extras, size):
    """Resize a square sample to size x size: the image by area (down) or linear (up) interpolation,
    the mask and tissue map by nearest neighbour, so labels keep their values."""
    import cv2

    if image.shape[0] == size and image.shape[1] == size:
        return image, mask, extras
    if "soft" in extras:
        raise ValueError("data.scale != 1 does not support KD soft labels")
    interp = cv2.INTER_AREA if size < image.shape[0] else cv2.INTER_LINEAR
    image = cv2.resize(np.ascontiguousarray(image), (size, size), interpolation=interp)
    mask = cv2.resize(np.ascontiguousarray(mask), (size, size), interpolation=cv2.INTER_NEAREST)
    extras = dict(extras)
    if "tissue" in extras:
        extras["tissue"] = cv2.resize(np.ascontiguousarray(extras["tissue"]), (size, size),
                                      interpolation=cv2.INTER_NEAREST)
    return image, mask, extras


def _to_sample(image, mask, sid, extras):
    out = {"image": normalize(image), "mask": torch.from_numpy(mask.astype(np.int64)), "id": sid}
    if "tissue" in extras:
        out["tissue"] = torch.from_numpy(extras["tissue"].astype(np.uint8))
    if "soft" in extras:
        out["soft"] = torch.from_numpy(extras["soft"].transpose(2, 0, 1).astype(np.float32) / 255.0)
    return out


class PatchDataset(Dataset):
    """Fixed-grid patches of one split.

    augment=True with aug_cfg=None keeps the baseline augmentation (D4 only).
    soft_labels: path to a (N, H, W, C) uint8 .npy aligned with the split's id list.
    scale: resize every patch to scaled_size(512, scale) before augmentation (training only;
    Validation is always read at 512 and the model input is resized instead, see ScaledModel).
    """

    def __init__(self, data_root, split, augment=False, aug_cfg=None, soft_labels=None, return_tissue=False,
                 scale=1.0):
        from .transforms import Augmenter

        self.data_root = Path(data_root)
        self.split = split
        self.scale = scale
        self.ids = read_ids(data_root, split)
        self.augmenter = Augmenter(aug_cfg if aug_cfg is not None else {"d4": True}) if augment else None
        self.soft_path = soft_labels
        self.return_tissue = return_tissue or soft_labels is not None
        self.root = self.data_root / "patches" / split
        cdir = cache_dir(data_root)
        self.cache_img = cdir / f"{split}_images.npy"
        self.cache_mask = cdir / f"{split}_masks.npy"
        self.use_cache = self.cache_img.exists() and self.cache_mask.exists()
        self._img = self._mask = self._soft = None
        m = load_manifest(str(data_root)).set_index("patch_id")
        pads = m.loc[self.ids, ["pad_right", "pad_bottom"]].to_numpy()
        self.pads = pads.astype(np.int64)
        self.sources = m.loc[self.ids, "source"].tolist()
        self.patients = m.loc[self.ids, "patient_id"].tolist()

    def __len__(self):
        return len(self.ids)

    def load(self, idx):
        if self.use_cache:
            if self._img is None:  # open lazily so each worker has its own handle
                self._img = np.load(self.cache_img, mmap_mode="r")
                self._mask = np.load(self.cache_mask, mmap_mode="r")
            return np.array(self._img[idx]), np.array(self._mask[idx])
        pid = self.ids[idx]
        image = np.asarray(Image.open(self.root / "images" / f"{pid}.png").convert("RGB"))
        # Read the mask unchanged. Never divide by 255.
        mask = np.asarray(Image.open(self.root / "masks" / f"{pid}.png"))
        return image, mask

    def tissue(self, idx):
        t = np.ones((PATCH, PATCH), dtype=np.uint8)
        pr, pb = self.pads[idx]
        if pr:
            t[:, PATCH - pr:] = 0
        if pb:
            t[PATCH - pb:, :] = 0
        return t

    def __getitem__(self, idx):
        image, mask = self.load(idx)
        extras = {}
        if self.return_tissue:
            extras["tissue"] = self.tissue(idx)
        if self.soft_path is not None:
            if self._soft is None:
                self._soft = np.load(self.soft_path, mmap_mode="r")
            extras["soft"] = np.array(self._soft[idx])
        if self.scale != 1:
            image, mask, extras = rescale(image, mask, extras, scaled_size(PATCH, self.scale))
        if self.augmenter is not None:
            image, mask, extras = self.augmenter(image, mask, extras, _rng())
        return _to_sample(image, mask, self.ids[idx], extras)


# --- ROI crops -------------------------------------------------------------------

GRID = 16  # stride of the coordinate index used to pick crop centres


def roi_paths(data_root, split, roi_id):
    cdir = cache_dir(data_root) / "rois" / split
    return cdir / f"{roi_id}_img.npy", cdir / f"{roi_id}_mask.npy"


def build_roi_index(data_root, split):
    """Per ROI: coarse (GRID-strided) coordinates of valid, in-situ and normal-gland pixels."""
    path = cache_dir(data_root) / f"roi_index_{split}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    index = {}
    for rid in read_ids(data_root, split, kind="roi"):
        _, mpath = roi_paths(data_root, split, rid)
        if not mpath.exists():
            raise FileNotFoundError(f"{mpath} missing; run scripts/cache_data.py first")
        mask = np.load(mpath, mmap_mode="r")
        coarse = np.array(mask[GRID // 2::GRID, GRID // 2::GRID])
        index[rid] = {
            "shape": mask.shape,
            "uniform": np.argwhere(coarse != IGNORE_INDEX).astype(np.int32),
            "insitu": np.argwhere(coarse == 2).astype(np.int32),
            "normal": np.argwhere(coarse == 3).astype(np.int32),
        }
    path.write_bytes(pickle.dumps(index))
    return index


def crop_with_pad(arr, y0, x0, size, fill):
    """Crop arr[y0:y0+size, x0:x0+size], filling outside the array with `fill`."""
    h, w = arr.shape[:2]
    out = np.full((size, size) + arr.shape[2:], fill, dtype=arr.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, h), min(x0 + size, w)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = arr[ys:ye, xs:xe]
    return out


class RoiCropDataset(Dataset):
    """Random crops from full Train ROIs (needs the ROI cache).

    Each sample picks a mode from `mix` (uniform / insitu / normal), then a ROI
    weighted by how many index points it has for that mode, then a point, and
    crops `crop` x `crop` around it with jitter. Outside the ROI the image is
    white and the mask 255, as in the course padding.

    scale != 1: the crop covers crop / scale native pixels and is resized to
    crop x crop (scale 0.5: a 512 px crop shows 1024 native pixels).
    """

    def __init__(self, data_root, split="train", crop=512, mix=None, epoch_len=None, aug_cfg=None, scale=1.0):
        from .transforms import Augmenter

        self.data_root = Path(data_root)
        self.split = split
        self.crop = crop
        self.src = int(round(crop / scale))  # crop side in native pixels
        mix = mix or {"uniform": 1.0}
        self.modes = list(mix)
        p = np.array([mix[k] for k in self.modes], dtype=np.float64)
        self.mode_p = p / p.sum()
        self.index = build_roi_index(data_root, split)
        self.rois = list(self.index)
        self.roi_w = {}
        for mode in self.modes:
            w = np.array([len(self.index[r][mode]) for r in self.rois], dtype=np.float64)
            self.roi_w[mode] = w / w.sum() if w.sum() > 0 else None
        self.epoch_len = epoch_len or len(read_ids(data_root, split))
        self.augmenter = Augmenter(aug_cfg) if aug_cfg else None
        self._arrays = {}

    def __len__(self):
        return self.epoch_len

    def arrays(self, rid):
        if rid not in self._arrays:
            ipath, mpath = roi_paths(self.data_root, self.split, rid)
            self._arrays[rid] = (np.load(ipath, mmap_mode="r"), np.load(mpath, mmap_mode="r"))
        return self._arrays[rid]

    def __getitem__(self, idx):
        rng = _rng()
        mode = self.modes[rng.choice(len(self.modes), p=self.mode_p)]
        if self.roi_w[mode] is None:
            mode = "uniform"
        rid = self.rois[rng.choice(len(self.rois), p=self.roi_w[mode])]
        pts = self.index[rid][mode]
        cy, cx = pts[rng.integers(len(pts))] * GRID + rng.integers(0, GRID, size=2)
        src = self.src
        j = src // 4
        y0 = int(cy - src // 2 + rng.integers(-j, j + 1))
        x0 = int(cx - src // 2 + rng.integers(-j, j + 1))
        img_arr, mask_arr = self.arrays(rid)
        image = crop_with_pad(img_arr, y0, x0, src, 255)
        mask = crop_with_pad(mask_arr, y0, x0, src, IGNORE_INDEX)
        extras = {"tissue": self._tissue(mask_arr.shape, y0, x0)}
        if src != self.crop:
            image, mask, extras = rescale(image, mask, extras, self.crop)
        if self.augmenter is not None:
            image, mask, extras = self.augmenter(image, mask, extras, rng)
        return _to_sample(image, mask, f"{rid}@{y0},{x0}", extras)

    def _tissue(self, shape, y0, x0):
        t = np.zeros((self.src, self.src), dtype=np.uint8)
        h, w = shape
        ys, xs = max(y0, 0), max(x0, 0)
        ye, xe = min(y0 + self.src, h), min(x0 + self.src, w)
        if ye > ys and xe > xs:
            t[ys - y0:ye - y0, xs - x0:xe - x0] = 1
        return t


# --- Sampling ---------------------------------------------------------------------

def class_aware_weights(data_root, ids, insitu=3.0, normal=6.0, min_frac=0.01):
    """Patch weight w = 1 + insitu*[in situ >= min_frac] + normal*[normal gland >= min_frac]."""
    m = load_manifest(str(data_root)).set_index("patch_id").loc[ids]
    valid = m["valid_pixels"].clip(lower=1)
    has_is = (m["class_2_pixels"] > 0) & (m["class_2_pixels"] >= min_frac * valid)
    has_ng = (m["class_3_pixels"] > 0) & (m["class_3_pixels"] >= min_frac * valid)
    w = 1.0 + insitu * has_is.to_numpy() + normal * has_ng.to_numpy()
    return torch.as_tensor(w, dtype=torch.double)
