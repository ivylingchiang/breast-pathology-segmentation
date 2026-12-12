import random
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from .common import manifest


class PatchDataset(Dataset):
    def __init__(self, root, split, augment=False, rows=None, stain=False, context_scale=1, context_cache_rois=0):
        self.base, self.rows = manifest(root, split=split)
        if rows is not None:
            self.rows = rows
        self.augment = augment
        self.stain = stain
        if context_scale not in {1, 2, 4}:
            raise ValueError("context_scale must be 1, 2, or 4")
        self.context_scale = context_scale
        if not isinstance(context_cache_rois, int) or context_cache_rois < 0:
            raise ValueError("context_cache_rois must be a nonnegative integer")
        self.context_cache_rois = context_cache_rois
        self._roi_cache = OrderedDict()
        if context_scale > 1:
            self.roi_base, roi_rows = manifest(root, kind="roi", split=split)
            self.rois = {row["roi_id"]: row for row in roi_rows}
            for row in self.rows:
                roi = self.rois.get(row["roi_id"])
                if roi is None or row["split"] != split or roi["patient_id"] != row["patient_id"]:
                    raise ValueError("Context ROI must belong to the same patient and official split as its patch")
        if stain and (not augment or split != "train"):
            raise ValueError("Stain augmentation requires augmented Train data")
        self.color_jitter = ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __len__(self):
        return len(self.rows)

    def context_image(self, row, size):
        """Read RGB only; ROI labels never enter the context branch."""
        roi = self.rois[row["roi_id"]]
        width, height = size
        extent = (width * self.context_scale, height * self.context_scale)
        left = int(row["x"]) - (extent[0] - width) // 2
        top = int(row["y"]) - (extent[1] - height) // 2
        canvas = Image.new("RGB", extent, "white")
        key = row["roi_id"]
        source = self._roi_cache.pop(key, None)
        if source is None:
            with Image.open(self.roi_base / roi["image_path"]) as original:
                source = original.convert("RGB")
        if self.context_cache_rois:
            self._roi_cache[key] = source
            while len(self._roi_cache) > self.context_cache_rois:
                self._roi_cache.popitem(last=False)
        right, bottom = min(left + extent[0], source.width), min(top + extent[1], source.height)
        x0, y0 = max(0, left), max(0, top)
        if right > x0 and bottom > y0:
            canvas.paste(source.crop((x0, y0, right, bottom)), (x0 - left, y0 - top))
        return canvas.resize(size, Image.Resampling.BILINEAR)

    def jitter_pair(self, local, context):
        order, brightness, contrast, saturation, hue = self.color_jitter.get_params(
            self.color_jitter.brightness, self.color_jitter.contrast,
            self.color_jitter.saturation, self.color_jitter.hue)
        factors = [brightness, contrast, saturation, hue]
        transforms = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue]
        for index in order:
            if factors[index] is not None:
                local = transforms[index](local, factors[index])
                context = transforms[index](context, factors[index])
        return local, context

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.base / row["image_path"]) as source:
            image = source.convert("RGB")
        with Image.open(self.base / row["mask_path"]) as source:
            target = np.array(source, dtype=np.int64)
        with Image.open(self.base / row["valid_mask_path"]) as source:
            valid = np.array(source) == 1
        target[~valid] = 255
        context = self.context_image(row, image.size) if self.context_scale > 1 else None
        if self.augment:
            if context is None:
                image = self.color_jitter(image)
            else:
                image, context = self.jitter_pair(image, context)
        # Shared photometric parameters, followed by identical geometry for both views.
        if context is not None:
            pair = Image.new("RGB", (image.width * 2, image.height))
            pair.paste(image, (0, 0)); pair.paste(context, (image.width, 0))
            image = pair
        image = np.array(image)
        if self.stain:
            from .strategies import stain_augment
            stain_valid = target != 255
            if context is not None:
                stain_valid = np.concatenate([stain_valid, np.ones_like(stain_valid)], axis=1)
            image = stain_augment(image, stain_valid)
        if context is not None:
            local, surrounding = np.split(image, 2, axis=1)
            image = np.concatenate([local, surrounding], axis=2)
        if self.augment:
            turns = random.randrange(4)
            image, target = np.rot90(image, turns), np.rot90(target, turns)
            if random.random() < 0.5:
                image, target = np.fliplr(image), np.fliplr(target)
            if random.random() < 0.5:
                image, target = np.flipud(image), np.flipud(target)
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)
        copies = 2 if context is not None else 1
        image = (image - self.mean.repeat(copies, 1, 1)) / self.std.repeat(copies, 1, 1)
        return image, torch.from_numpy(target.copy()).long(), row["patch_id"]


def make_dataset(config, split, rows=None, augment=None):
    if augment is None:
        augment = split == "train" and config.get("augment", False)
    return PatchDataset(config["data_root"], split, augment=augment, rows=rows,
                        stain=augment and config.get("stain_augment", False),
                        context_scale=config.get("context_scale", 1), context_cache_rois=config.get("context_cache_rois", 0))


def overfit_rows(root, count):
    _, rows = manifest(root, split="train")
    # Prefer patches containing all four classes, avoiding a trivial all-background test.
    rows.sort(key=lambda r: min(int(r[f"class_{c}_pixels"]) for c in range(4)), reverse=True)
    if count < 2 or count > len(rows):
        raise ValueError("Overfit sample count must be between 2 and the Train size.")
    return rows[:count]
