import random
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from .common import manifest


def _shared_color_jitter(jitter, primary, secondary=None):
    """Apply identical ColorJitter parameters to one image or a local/context pair."""
    if secondary is None:
        return jitter(primary), None
    order, brightness, contrast, saturation, hue = jitter.get_params(
        jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue
    )
    factors = [brightness, contrast, saturation, hue]
    transforms = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue]
    for index in order:
        if factors[index] is not None:
            primary = transforms[index](primary, factors[index])
            secondary = transforms[index](secondary, factors[index])
    return primary, secondary


class PatchDataset(Dataset):
    def __init__(self, root, split, augment=False, rows=None, stain=False, context_scale=1,
                 context_cache_rois=0, stain_scale_range=(0.8, 1.2), stain_shift_range=(-0.02, 0.02)):
        self.base, self.rows = manifest(root, split=split)
        if rows is not None:
            self.rows = rows
        self.augment = augment
        self.stain = stain
        self.stain_scale_range = tuple(float(v) for v in stain_scale_range)
        self.stain_shift_range = tuple(float(v) for v in stain_shift_range)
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
        return _shared_color_jitter(self.color_jitter, local, context)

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
            image, context = _shared_color_jitter(self.color_jitter, image, context)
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
            image = stain_augment(
                image, stain_valid,
                scale_range=self.stain_scale_range,
                shift_range=self.stain_shift_range,
            )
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


class RoiCropTrainDataset(Dataset):
    """Multi-scale random ROI cropping restricted strictly to the official Train split.

    Samples random (optionally multi-scale) crops from Train ROIs with nearest-neighbor mask
    resizing and exact ignore=255 preservation. Never reads Validation or Test ROIs.
    """

    def __init__(self, root, split, augment=True, stain=False, crop_scales=(1.0, 1.5, 2.0),
                 rare_mix=(0.25, 0.25), length=3583, seed=42, context_scale=1,
                 stain_scale_range=(0.8, 1.2), stain_shift_range=(-0.02, 0.02)):
        if split != "train":
            raise ValueError("RoiCropTrainDataset is strictly restricted to the official Train split")
        if context_scale not in {1, 2, 4}:
            raise ValueError("context_scale must be 1, 2, or 4")
        self.roi_base, self.roi_rows = manifest(root, kind="roi", split="train")
        if any(r["split"] != "train" for r in self.roi_rows):
            raise ValueError("Non-train ROI detected in RoiCropTrainDataset")
        self.augment = augment
        self.stain = stain
        self.context_scale = int(context_scale)
        self.stain_scale_range = tuple(float(v) for v in stain_scale_range)
        self.stain_shift_range = tuple(float(v) for v in stain_shift_range)
        self.crop_scales = tuple(float(s) for s in crop_scales)
        self.insitu_prob, self.normal_prob = float(rare_mix[0]), float(rare_mix[1])
        self.length = int(length)
        self.color_jitter = ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.03)
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

        # Preload Train ROIs (~2.3 GiB RGB total) for fast random multi-scale crops without Val/Test access.
        self._images = []
        self._masks = []
        self._insitu_rois = []
        self._normal_rois = []
        self._valid_rois = []
        self._roi_area_weights = []
        for idx, row in enumerate(self.roi_rows):
            with Image.open(self.roi_base / row["image_path"]) as src:
                img = src.convert("RGB")
            with Image.open(self.roi_base / row["mask_path"]) as src:
                mask = np.array(src, dtype=np.uint8)
            with Image.open(self.roi_base / row["valid_mask_path"]) as src:
                valid = np.array(src) == 1
            mask[~valid] = 255
            self._images.append(img)
            self._masks.append(mask)
            n_valid = int((mask != 255).sum())
            if n_valid > 0:
                self._valid_rois.append(idx)
                self._roi_area_weights.append(np.sqrt(float(n_valid)))
            if int((mask == 2).sum()) >= 64:
                self._insitu_rois.append(idx)
            if int((mask == 3).sum()) >= 64:
                self._normal_rois.append(idx)
        w = np.asarray(self._roi_area_weights, dtype=np.float64)
        self._roi_probs = w / w.sum()

    def __len__(self):
        return self.length

    def _pick_center(self, mask, target_class):
        if target_class is not None:
            ys, xs = np.nonzero(mask == target_class)
            if len(ys) > 0:
                k = int(np.random.randint(0, len(ys)))
                return int(xs[k]), int(ys[k])
        ys, xs = np.nonzero(mask != 255)
        if len(ys) > 0:
            k = int(np.random.randint(0, len(ys)))
            return int(xs[k]), int(ys[k])
        h, w = mask.shape
        return w // 2, h // 2

    @staticmethod
    def _crop_rgb_canvas(roi_img, left, top, size):
        rw, rh = roi_img.size
        canvas = Image.new("RGB", (size, size), "white")
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(rw, left + size), min(rh, top + size)
        if x1 > x0 and y1 > y0:
            canvas.paste(roi_img.crop((x0, y0, x1, y1)), (x0 - left, y0 - top))
        return canvas

    def __getitem__(self, index):
        u = float(np.random.random())
        target_cls = None
        if u < self.insitu_prob and self._insitu_rois:
            roi_idx = int(np.random.choice(self._insitu_rois))
            target_cls = 2
        elif u < self.insitu_prob + self.normal_prob and self._normal_rois:
            roi_idx = int(np.random.choice(self._normal_rois))
            target_cls = 3
        else:
            roi_idx = int(np.random.choice(self._valid_rois, p=self._roi_probs))

        roi_img = self._images[roi_idx]
        roi_mask = self._masks[roi_idx]
        rw, rh = roi_img.size

        scale = float(np.random.choice(self.crop_scales))
        crop_size = max(512, int(round(512 * scale)))
        cx, cy = self._pick_center(roi_mask, target_cls)
        jitter = crop_size // 4
        cx += int(np.random.randint(-jitter, jitter + 1))
        cy += int(np.random.randint(-jitter, jitter + 1))
        left = int(np.clip(cx - crop_size // 2, -crop_size // 4, max(0, rw - crop_size // 2)))
        top = int(np.clip(cy - crop_size // 2, -crop_size // 4, max(0, rh - crop_size // 2)))

        canvas_img = self._crop_rgb_canvas(roi_img, left, top, crop_size)
        canvas_mask = np.full((crop_size, crop_size), 255, dtype=np.uint8)
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(rw, left + crop_size), min(rh, top + crop_size)
        if x1 > x0 and y1 > y0:
            canvas_mask[y0 - top:y1 - top, x0 - left:x1 - left] = roi_mask[y0:y1, x0:x1]

        context_img = None
        if self.context_scale > 1:
            ctx_size = crop_size * self.context_scale
            ctx_left = left - (ctx_size - crop_size) // 2
            ctx_top = top - (ctx_size - crop_size) // 2
            context_img = self._crop_rgb_canvas(roi_img, ctx_left, ctx_top, ctx_size)
            context_img = context_img.resize((512, 512), Image.Resampling.BILINEAR)

        if crop_size != 512:
            canvas_img = canvas_img.resize((512, 512), Image.Resampling.BILINEAR)
            canvas_mask = np.array(
                Image.fromarray(canvas_mask).resize((512, 512), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )

        if self.augment:
            canvas_img, context_img = _shared_color_jitter(self.color_jitter, canvas_img, context_img)
        if context_img is not None:
            pair = Image.new("RGB", (canvas_img.width * 2, canvas_img.height))
            pair.paste(canvas_img, (0, 0))
            pair.paste(context_img, (canvas_img.width, 0))
            canvas_img = pair
        image = np.array(canvas_img)
        target = canvas_mask.astype(np.int64)
        if self.stain:
            from .strategies import stain_augment
            stain_valid = target != 255
            if context_img is not None:
                stain_valid = np.concatenate([stain_valid, np.ones_like(stain_valid)], axis=1)
            image = stain_augment(
                image, stain_valid,
                scale_range=self.stain_scale_range,
                shift_range=self.stain_shift_range,
            )
        if context_img is not None:
            local_arr, ctx_arr = np.split(image, 2, axis=1)
            image = np.concatenate([local_arr, ctx_arr], axis=2)
        if self.augment:
            turns = int(np.random.randint(0, 4))
            image, target = np.rot90(image, turns), np.rot90(target, turns)
            if np.random.random() < 0.5:
                image, target = np.fliplr(image), np.fliplr(target)
            if np.random.random() < 0.5:
                image, target = np.flipud(image), np.flipud(target)

        image_t = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255)
        copies = 2 if context_img is not None else 1
        image_t = (image_t - self.mean.repeat(copies, 1, 1)) / self.std.repeat(copies, 1, 1)
        return image_t, torch.from_numpy(target.copy()).long(), self.roi_rows[roi_idx]["roi_id"]


def make_dataset(config, split, rows=None, augment=None):
    if augment is None:
        augment = split == "train" and config.get("augment", False)
    stain_scale = config.get("stain_scale_range", (0.8, 1.2))
    stain_shift = config.get("stain_shift_range", (-0.02, 0.02))
    if split == "train" and config.get("train_roi_crop", False) and rows is None:
        return RoiCropTrainDataset(
            config["data_root"],
            split,
            augment=augment,
            stain=augment and config.get("stain_augment", False),
            crop_scales=config.get("roi_crop_scales", [1.0, 1.35, 1.75]),
            rare_mix=config.get("roi_crop_rare_mix", [0.25, 0.25]),
            length=config.get("roi_crop_length", 3583),
            seed=config.get("seed", 42),
            context_scale=config.get("context_scale", 1),
            stain_scale_range=stain_scale,
            stain_shift_range=stain_shift,
        )
    return PatchDataset(config["data_root"], split, augment=augment, rows=rows,
                        stain=augment and config.get("stain_augment", False),
                        context_scale=config.get("context_scale", 1),
                        context_cache_rois=config.get("context_cache_rois", 0),
                        stain_scale_range=stain_scale, stain_shift_range=stain_shift)


def overfit_rows(root, count):
    _, rows = manifest(root, split="train")
    # Prefer patches containing all four classes, avoiding a trivial all-background test.
    rows.sort(key=lambda r: min(int(r[f"class_{c}_pixels"]) for c in range(4)), reverse=True)
    if count < 2 or count > len(rows):
        raise ValueError("Overfit sample count must be between 2 and the Train size.")
    return rows[:count]
