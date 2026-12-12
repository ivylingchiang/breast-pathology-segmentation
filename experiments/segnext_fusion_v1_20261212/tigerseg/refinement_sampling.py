"""Train-only, mildly balanced sampling with patient caps and frozen hard negatives."""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np
import torch

from .common import manifest, manifest_hashes, project_path


def file_hash(path):
    with project_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sampling_artifacts(config):
    keys = ["hard_negative_manifest", "hard_positive_manifest", "train_scope", "init_checkpoint"]
    return {str(project_path(config[k])): file_hash(config[k]) for k in keys if config.get(k)}


def load_hard_negatives(config):
    """Require every official Train ID exactly once, matching its patient and dataset."""
    path = project_path(config["hard_negative_manifest"])
    table = json.loads(path.read_text())
    if table.get("schema") != 1 or table.get("split") != "train":
        raise ValueError("Hard-negative manifest must be schema 1 and Train-only")
    if table.get("manifest_hashes") != manifest_hashes(config["data_root"]):
        raise ValueError("Hard-negative dataset manifests changed")
    if table.get("checkpoint_sha256") != file_hash(config["hard_negative_checkpoint"]):
        raise ValueError("Hard-negative source checkpoint changed")
    if config.get("train_scope"):
        from .train_scope import verify_initialization
        verify_initialization(config, torch.load(project_path(config["hard_negative_checkpoint"]), map_location="cpu", weights_only=False))
    from .train_scope import scope_rows
    rows = scope_rows(config) if config.get("train_scope") else manifest(config["data_root"], split="train")[1]
    expected = {r["patch_id"]: r for r in rows}
    records = table.get("patches", [])
    if len(records) != len(expected) or {r["patch_id"] for r in records} != set(expected):
        raise ValueError("Hard-negative manifest must contain all official Train IDs exactly once")
    scores = {}
    for record in records:
        row = expected[record["patch_id"]]
        score = record["score"]
        if (record.get("split") != "train" or record.get("patient_id") != row["patient_id"]
                or not math.isfinite(score) or not 0 <= score <= 1
                or record.get("other_pixels") != int(row["class_0_pixels"])):
            raise ValueError("Invalid Train-only hard-negative record")
        scores[record["patch_id"]] = score
    return scores


def cap_patient_mass(weights, patients, multiplier):
    """Redistribute probability above multiplier / patient_count; preserve within-patient ratios."""
    if not math.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Patient cap multiplier must be finite and >= 1")
    unique = sorted(set(patients))
    ids = np.array([unique.index(patient) for patient in patients])
    original = np.bincount(ids, weights=weights, minlength=len(unique))
    active = original > 0
    cap = min(1.0, multiplier / active.sum())
    final = np.zeros_like(original)
    remaining = active.copy()
    while remaining.any():
        proposed = original[remaining] / original[remaining].sum() * (1 - final.sum())
        over = proposed > cap + 1e-14
        indexes = np.flatnonzero(remaining)
        if not over.any():
            final[indexes] = proposed
            break
        final[indexes[over]] = cap
        remaining[indexes[over]] = False
    ratio = np.divide(final, original, out=np.zeros_like(final), where=active)
    return weights * ratio[ids]


def mixed_patch_weights(rows, config, hard_scores=None, positive_scores=None):
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("Mixed sampling requires nonempty official Train rows")
    if len({r["patch_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate Train patch IDs")
    counts = np.array([[int(r[f"class_{c}_pixels"]) for c in range(4)] for r in rows])
    if (counts < 0).any() or (counts.sum(1) == 0).any():
        raise ValueError("Mixed sampling requires valid nonnegative Train pixel counts")
    balanced_fraction = config.get("sampling_balanced_fraction", .35)
    hard_fraction = config.get("sampling_hard_fraction", 0.0)
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in [balanced_fraction, hard_fraction]):
        raise ValueError("Sampling fractions must be finite and in [0, 1]")
    patients = [r["patient_id"] for r in rows]
    minimum = config.get("sampling_min_class_pixels", 64)
    if minimum < 1:
        raise ValueError("Minimum class pixels must be >= 1")
    balanced = np.zeros(len(rows), dtype=np.float64)
    supported = [c for c in range(4) if (counts[:, c] >= minimum).any()]
    if not supported:
        raise ValueError("No class meets minimum Train pixel count")
    for c in supported:
        groups = defaultdict(list)
        for i in np.flatnonzero(counts[:, c] >= minimum):
            groups[patients[i]].append(i)
        for indices in groups.values():
            balanced[indices] += 1 / (len(supported) * len(groups) * len(indices))
    base = (1 - balanced_fraction) * np.full(len(rows), 1 / len(rows)) + balanced_fraction * balanced
    if hard_fraction:
        if hard_scores is None or any(r["patch_id"] not in hard_scores for r in rows):
            raise ValueError("Frozen Train hard-negative scores required")
        scores = np.array([hard_scores[r["patch_id"]] for r in rows], dtype=np.float64)
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Hard-negative scores must be finite and in [0, 1]")
        top_fraction = config.get("sampling_hard_top_fraction", .25)
        if not math.isfinite(top_fraction) or not 0 < top_fraction <= 1:
            raise ValueError("Hard-negative top fraction must be in (0, 1]")
        groups = defaultdict(list)
        for i in np.flatnonzero((counts[:, 0] >= config.get("sampling_min_other_pixels", 1024)) & (scores > 0)):
            groups[patients[i]].append(i)
        if not groups:
            raise ValueError("No eligible Train hard negatives; set sampling_hard_fraction=0")
        hard = np.zeros(len(rows), dtype=np.float64)
        for indices in groups.values():
            indices = sorted(indices, key=lambda i: (-scores[i], rows[i]["patch_id"]))
            chosen = indices[:max(1, math.ceil(len(indices) * top_fraction))]
            hard[chosen] = scores[chosen] / scores[chosen].sum() / len(groups)
        base = (1 - hard_fraction) * base + hard_fraction * hard
    positive_fraction = config.get("sampling_positive_fraction", 0.0)
    if not math.isfinite(positive_fraction) or not 0 <= positive_fraction <= 1:
        raise ValueError("Positive fraction must be in [0,1]")
    if positive_fraction:
        if positive_scores is None or set(positive_scores) != {r["patch_id"] for r in rows}:
            raise ValueError("Frozen scoped Train positive scores required")
        scores = np.array([positive_scores[r["patch_id"]] for r in rows])
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Invalid hard positive scores")
        groups = defaultdict(list)
        for i in np.flatnonzero((counts[:, 2] >= config.get("sampling_min_positive_pixels", 256)) & (scores > 0)):
            groups[patients[i]].append(i)
        if not groups:
            raise ValueError("No hard positives; do not silently change the experiment")
        positive = np.zeros(len(rows), dtype=np.float64)
        for indices in groups.values():
            indices = sorted(indices, key=lambda i: (-scores[i], rows[i]["patch_id"]))
            chosen = indices[:max(1, math.ceil(len(indices) * .25))]
            positive[chosen] = scores[chosen] / scores[chosen].sum() / len(groups)
        base = (1 - positive_fraction) * base + positive_fraction * positive
    final = cap_patient_mass(base, patients, config.get("sampling_patient_cap_multiplier", 2.0))
    if not np.isfinite(final).all() or not np.isclose(final.sum(), 1.0):
        raise RuntimeError("Invalid sampling probabilities")
    return torch.tensor(final, dtype=torch.float64)


def load_hard_positives(config):
    from .train_scope import scope_rows
    table = json.loads(project_path(config["hard_positive_manifest"]).read_text())
    if table.get("schema") != 1 or table.get("split") != "train" or table.get("kind") != "positive":
        raise ValueError("Need a Train-only hard-positive table")
    if table.get("manifest_hashes") != manifest_hashes(config["data_root"]) or table.get("checkpoint_sha256") != file_hash(config["hard_positive_checkpoint"]):
        raise ValueError("Hard-positive provenance changed")
    if config.get("train_scope"):
        from .train_scope import verify_initialization
        verify_initialization(config, torch.load(project_path(config["hard_positive_checkpoint"]), map_location="cpu", weights_only=False))
    rows = {r["patch_id"]: r for r in scope_rows(config)}
    records = table["patches"]
    if len(records) != len(rows) or {r["patch_id"] for r in records} != set(rows):
        raise ValueError("Hard positives must cover the exact Train scope")
    scores = {}
    for record in records:
        row = rows[record["patch_id"]]
        score = record["score"]
        if record.get("split") != "train" or record.get("patient_id") != row["patient_id"] or record.get("positive_pixels") != int(row["class_2_pixels"]) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid scoped hard-positive record")
        scores[record["patch_id"]] = score
    return scores


def sampling_report(rows, weights):
    patient_mass = defaultdict(float)
    for row, weight in zip(rows, weights):
        patient_mass[row["patient_id"]] += float(weight)
    return dict(split="train", probabilities={r["patch_id"]: float(w) for r, w in zip(rows, weights)},
                patient_probability=dict(sorted(patient_mass.items())),
                class_presence_probability={str(c): sum(float(w) for r,w in zip(rows, weights) if int(r[f"class_{c}_pixels"]) > 0)
                                            for c in range(4)})
