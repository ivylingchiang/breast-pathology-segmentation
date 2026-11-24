"""Dataset for the TIGER 4-class patch package.

Each sample is a 512x512 RGB patch and an integer mask with values
{0, 1, 2, 3, 255}. 255 marks ignored pixels and is kept as is.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
NUM_CLASSES = 4
CLASS_NAMES = ["Other", "Invasive tumor", "In situ", "Normal gland"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_ids(data_root, split):
    path = Path(data_root) / f"{split}_patch_ids.txt"
    # utf-8-sig drops a BOM if the file has one.
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


class PatchDataset(Dataset):
    def __init__(self, data_root, split, augment=False):
        self.root = Path(data_root) / "patches" / split
        self.ids = read_ids(data_root, split)
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def load(self, patch_id):
        image = np.asarray(Image.open(self.root / "images" / f"{patch_id}.png").convert("RGB"))
        # Read the mask unchanged. Never divide by 255.
        mask = np.asarray(Image.open(self.root / "masks" / f"{patch_id}.png"))
        return image, mask

    def __getitem__(self, idx):
        patch_id = self.ids[idx]
        image, mask = self.load(patch_id)

        if self.augment:
            # Geometric transforms only, applied to image and mask together.
            # Flips and 90-degree rotations need no interpolation.
            if np.random.rand() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                image, mask = image[::-1], mask[::-1]
            k = np.random.randint(4)
            image, mask = np.rot90(image, k), np.rot90(mask, k)

        image = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))
        return image, mask, patch_id
