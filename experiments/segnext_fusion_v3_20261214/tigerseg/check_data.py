"""Validate official splits and files without training or choosing model settings."""
import argparse
import hashlib
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

from .common import CLASS_NAMES, data_paths, manifest, manifest_hashes, project_path, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_record(base, row, kind, full):
    expected_size = (512, 512) if kind == "patch" else (int(row["width"]), int(row["height"]))
    with Image.open(base / row["image_path"]) as image:
        require(image.size == expected_size and image.mode == "RGB", f"Image header mismatch: {row}")
    with Image.open(base / row["mask_path"]) as mask:
        require(mask.size == expected_size and mask.mode == "L", f"Mask header mismatch: {row}")
        target = np.array(mask) if full else None
    with Image.open(base / row["valid_mask_path"]) as mask:
        require(mask.size == expected_size and mask.mode == "L", f"Valid-mask header mismatch: {row}")
        valid = np.array(mask) if full else None
    if full:
        require(np.isin(target, [0, 1, 2, 3, 255]).all(), f"Invalid class value: {row}")
        require(np.isin(valid, [0, 1]).all(), f"Invalid valid-mask value: {row}")
        require(np.array_equal(target != 255, valid == 1), f"Validity disagreement: {row}")
        require(int((valid == 1).sum()) == int(row["valid_pixels"]), f"Valid count mismatch: {row}")
        counts = np.bincount(target.ravel(), minlength=256)
        for c in range(4):
            require(int(counts[c]) == int(row[f"class_{c}_pixels"]), f"Class count mismatch: {row}")


def check_alignment(root, sample_count=16):
    patch_base, patches = manifest(root)
    roi_base, rois = manifest(root, kind="roi")
    roi_lookup = {r["roi_id"]: r for r in rois}
    chosen = np.random.default_rng(42).choice(len(patches), min(sample_count, len(patches)), replace=False)
    for index in chosen:
        row = patches[index]
        roi = roi_lookup[row["roi_id"]]
        x, y, w, h = (int(row[k]) for k in ["x", "y", "crop_width", "crop_height"])
        for key in ["image_path", "mask_path", "valid_mask_path"]:
            with Image.open(roi_base / roi[key]) as image:
                expected = np.array(image.crop((x, y, x+w, y+h)))
            with Image.open(patch_base / row[key]) as image:
                actual = np.array(image)[:h, :w]
            require(np.array_equal(actual, expected), f"Patch/ROI pixel alignment mismatch: {row['patch_id']} {key}")
    return len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="Tiger")
    parser.add_argument("--full", action="store_true", help="Read all masks and verify values/counts, not just PNG headers")
    parser.add_argument("--checksums", action="store_true", help="Verify every file in the supplied SHA256SUMS manifests")
    parser.add_argument("--output", default="output/data_check.json")
    args = parser.parse_args()
    patch_base, patches = manifest(args.data_root)
    roi_base, rois = manifest(args.data_root, kind="roi")
    require(len(patches) == 5113 and len(rois) == 288, "Unexpected dataset size")
    require(len({r['patch_id'] for r in patches}) == len(patches), "Duplicate patch IDs")
    require(len({r['roi_id'] for r in rois}) == len(rois), "Duplicate ROI IDs")
    roi_lookup = {r["roi_id"]: r for r in rois}
    for row in patches:
        parent = roi_lookup[row["roi_id"]]
        require(all(row[k] == parent[k] for k in ["split", "patient_id", "source"]), f"ROI identity mismatch: {row}")
        x, y, w, h = (int(row[k]) for k in ["x", "y", "crop_width", "crop_height"])
        require(int(row["patch_size"]) == 512 and int(row["stride"]) == 512, "Unexpected patch grid")
        require(x % 512 == 0 and y % 512 == 0 and x >= 0 and y >= 0, "Invalid coordinates")
        require(w == min(512, int(parent["width"]) - x) and h == min(512, int(parent["height"]) - y), "Invalid crop dimensions")
        require(w > 0 and h > 0 and w + int(row["pad_right"]) == 512 and h + int(row["pad_bottom"]) == 512, "Invalid padding")
    report = {"full_mask_validation": args.full, "manifest_hashes": manifest_hashes(args.data_root), "splits": {}}
    patients = {}
    expected = {"train": (3583, 199, 137), "validation": (764, 46, 29), "test": (766, 43, 29)}
    for split, counts in expected.items():
        ps = [r for r in patches if r["split"] == split]
        rs = [r for r in rois if r["split"] == split]
        patients[split] = {r["patient_id"] for r in rs}
        require((len(ps), len(rs), len(patients[split])) == counts, f"Unexpected split size: {split}")
        pixels = [sum(int(r[f"class_{c}_pixels"]) for r in ps) for c in range(4)]
        roi_pixels = [sum(int(r[f"class_{c}_pixels"]) for r in rs) for c in range(4)]
        require(pixels == roi_pixels, f"Patch/ROI class totals differ: {split}")
        report["splits"][split] = {"patches": len(ps), "rois": len(rs), "patients": len(patients[split]), "source_rois": dict(Counter(r["source"] for r in rs)), "valid_class_pixels": dict(zip(CLASS_NAMES, pixels)), "class_percent": dict(zip(CLASS_NAMES, [100 * p / sum(pixels) for p in pixels]))}
        for kind, base, rows, folder in [("patch", patch_base, ps, "patches"), ("roi", roi_base, rs, "rois")]:
            ids = {r[f"{kind}_id"] for r in rows}
            require(set((patch_base / f"{split}_{kind}_ids.txt").read_text().splitlines()) == ids, f"Split list mismatch: {split}/{kind}")
            for subfolder in ["images", "masks", "valid_masks"]:
                require({p.stem for p in (base / folder / split / subfolder).glob("*.png")} == ids, f"File set mismatch: {folder}/{split}/{subfolder}")
            for row in tqdm(rows, desc=f"check {split} {kind}"):
                check_record(base, row, kind, args.full)
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        require(not (patients[a] & patients[b]), f"Patient leakage: {a}/{b}")
    report["patient_overlap"] = 0
    report["aligned_patch_samples"] = check_alignment(args.data_root)
    if args.checksums:
        checked = 0
        for base, suffix in [(patch_base, "patches"), (roi_base, "rois")]:
            lines = (base / f"SHA256SUMS_{suffix}.txt").read_text().splitlines()
            for line in tqdm(lines, desc=f"SHA256 {suffix}"):
                expected_hash, relative = line.split(maxsplit=1)
                path = (base / relative.lstrip("*")).resolve()
                require(path.is_relative_to(base.resolve()), "Checksum path escapes data directory")
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                require(actual == expected_hash, f"SHA256 mismatch: {path}")
                checked += 1
        report["sha256_files_verified"] = checked
    write_json(project_path(args.output), report)
    print(f"Data checks passed. Report: {project_path(args.output)}")


if __name__ == "__main__":
    main()
