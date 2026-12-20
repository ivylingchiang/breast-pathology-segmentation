"""Config loading with `_base_` inheritance and defaults.

A config may name a parent with `_base_: path/to/parent.yaml` (relative to
the repo root). Parents are merged first, then the child overrides them,
key by key for nested dicts. DEFAULTS sit under everything.

DEFAULTS reproduce the baseline recipe (B1-B3), so the original configs in
configs/b*_*.yaml still train exactly as before.
"""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "name": None,
    "stage": None,
    "priority": "P0",
    "data_root": "data/TIGER_4class_student",
    "seed": 42,
    "model": {
        "arch": "Unet",              # any smp arch, or "PFM"
        "encoder": "resnet34",
        "encoder_weights": "imagenet",
        # PFM only
        "backbone": "hf:owkin/phikon-v2",
        "pretrained": True,
        "layers": [5, 11, 17, 23],
        "adapter": False,
        "grad_checkpointing": False,
        "drop_path": 0.0,            # stochastic depth rate of the ViT blocks
        "freeze_blocks": 0,          # freeze the patch embedding and the first N ViT blocks
        "input_norm": "none",        # none: ViT gets the ImageNet-normalised input | model: its own mean/std
        "decoder": "upernet",        # upernet | upernet_noppm (no pyramid pooling) | mlp (SegFormer-style head)
    },
    "data": {
        "source": "patches",         # patches | roi_crop
        "crop": 512,
        "scale": 1.0,                # model input resolution / native (0.5: half resolution, twice the field
                                     # of view per pixel); crop is in model pixels. Inference resizes to match.
        "epoch_len": None,           # roi_crop: samples per epoch (default = #train patches)
        "roi_crop_mix": {"uniform": 0.5, "insitu": 0.25, "normal": 0.25},
        "sampler": "uniform",        # uniform | class_aware
        "sampler_weights": {"insitu": 3.0, "normal": 6.0, "min_frac": 0.01},
        "aug": {"d4": True, "hed": False, "color": False, "geo": False, "blur": False,
                # HED jitter strength: scale U(1-s, 1+s), shift U(-b, b); b = s when None
                "hed_sigma": 0.05, "hed_beta_sigma": None},
    },
    "loss": {
        "ce": 1.0,
        "class_weights": None,       # None | sqrt_inv | [w0, w1, w2, w3]
        "label_smoothing": 0.0,
        "lovasz": 0.0,
        "lovasz_start_epoch": 1,
        "dice": 0.0,
        "focal": 0.0,
        "focal_gamma": 2.0,
        "subtype": 0.0,              # weight of the In situ vs Invasive term (losses.subtype_loss)
        "subtype_insitu_weight": 1.0,
    },
    "train": {
        "epochs": 10,
        "batch_size": 8,
        "grad_accum": 1,
        "lr": 3.0e-4,                # encoder LR (whole model when decoder_lr_mult == 1)
        "decoder_lr_mult": 1.0,
        "layer_decay": None,         # PFM: e.g. 0.85
        "weight_decay": 1.0e-4,
        "no_wd_norm_bias": False,
        "warmup_steps": 200,         # used when warmup_epochs is None
        "warmup_epochs": None,
        "grad_clip": None,
        "amp": "off",                # off | bf16 | fp16 (CUDA only)
        "ema": None,                 # e.g. 0.999
        "ema_device": None,          # "cpu": keep the EMA weights in CPU memory (see train.py EMA)
        "eval_every": 1,
        "save_final": False,         # also keep the last epoch's weights as weights/<name>/final.pt
        "num_workers": 6,
        "channels_last": False,
    },
    "init_from": None,               # checkpoint to start from (fine-tuning)
    "kd": None,                      # {soft_labels, alpha, T, on_ignored_tissue}
}


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_raw(path, seen=None):
    path = _resolve(path)
    seen = seen or set()
    if path in seen:
        raise ValueError(f"circular _base_ at {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base = raw.pop("_base_", None)
    if base is None:
        return raw
    return deep_merge(_load_raw(base, seen), raw)


def load_raw(path):
    """Merged config without defaults or validation (apply overrides, then from_dict)."""
    return _load_raw(path)


def load_config(path):
    return from_dict(_load_raw(path))


def from_dict(raw):
    cfg = deep_merge(DEFAULTS, raw)
    if not cfg["name"]:
        raise ValueError("config needs a name")
    return cfg


def dump_config(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
