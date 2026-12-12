import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]


def project_path(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


def read_config(path):
    path = project_path(path)
    config = yaml.safe_load(path.read_text())
    parent = config.pop("base", None)
    if parent:
        inherited = read_config(path.parent / parent)
        inherited.update(config)
        config = inherited
    return config


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def data_paths(root):
    root = project_path(root)
    patch = root if (root / "patches").is_dir() else root / "TIGER_4class_patches512_student_v5/TIGER_4class_student"
    roi = root if (root / "rois").is_dir() else root / "TIGER_4class_fullROI_student_v5/TIGER_4class_student"
    if not (patch / "patch_manifest.csv").is_file():
        raise FileNotFoundError(f"Patch manifest not found under {root}")
    return patch, roi


def manifest(root, kind="patch", split=None):
    patch, roi = data_paths(root)
    base = patch if kind == "patch" else roi
    with (base / f"{kind}_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return base, rows


def manifest_hashes(root):
    patch, roi = data_paths(root)
    paths = [patch / "patch_manifest.csv", roi / "roi_manifest.csv", patch / "class_map.json"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def runtime_device(name="cuda"):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run python -m tigerseg.check_env in the host terminal; training will not silently fall back to CPU.")
    return torch.device(name)


def amp_dtype(device, requested):
    if device.type != "cuda" or requested == "off":
        return None
    if requested == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16
