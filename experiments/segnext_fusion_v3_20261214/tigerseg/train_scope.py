"""Immutable patient-disjoint subsets inside the official Train split."""
import json

from .common import manifest, manifest_hashes, project_path


def scope_rows(config, heldout=False):
    _, rows = manifest(config["data_root"], split="train")
    path = config.get("train_scope")
    if not path:
        if heldout:
            raise ValueError("OOF prediction requires a Train scope")
        return rows
    scope = json.loads(project_path(path).read_text())
    if scope.get("schema") != 1 or scope.get("manifest_hashes") != manifest_hashes(config["data_root"]):
        raise ValueError("Invalid/stale Train scope")
    fit, hold = scope["fit_ids"], scope["holdout_ids"]
    expected = {r["patch_id"] for r in rows}
    if not fit or not hold or len(set(fit)) != len(fit) or len(set(hold)) != len(hold) or set(fit) & set(hold) or set(fit) | set(hold) != expected:
        raise ValueError("Train scope must partition official Train IDs exactly once")
    patients = {r["patch_id"]: r["patient_id"] for r in rows}
    if {patients[i] for i in fit} & {patients[i] for i in hold}:
        raise ValueError("OOF fit/holdout patients overlap")
    selected = set(hold if heldout else fit)
    return [r for r in rows if r["patch_id"] in selected]


def verify_initialization(config, source):
    if source.get("manifest_hashes") != manifest_hashes(config["data_root"]) or source["config"].get("overfit"):
        raise ValueError("Initialization must match the official dataset")
    if {r["patch_id"] for r in scope_rows(config)} != {r["patch_id"] for r in scope_rows(source["config"])}:
        raise ValueError("Initialization saw patients outside this Train scope")
