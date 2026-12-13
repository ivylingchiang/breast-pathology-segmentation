"""Serial, resumable experiments inspired by Biototem, TIAger, and AIVIS.

Only the official Train split is fitted. All selection/export uses Validation.
"""
import fcntl
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import torch

from .common import PROJECT, manifest_hashes, project_path, read_config, write_json
from .models import build_model
from .train import atomic_save

GROUPS = [
    ("Biototem adaptation", ["H_biototem_van_b2"], None),
    ("TIAger adaptation", [f"I_tiager_seed{s}" for s in [42, 43, 44]], "I_tiager_ensemble"),
    ("AIVIS adaptation", [f"J_aivis_seed{s}" for s in [42, 43]], "J_aivis_ensemble"),
]
STATUS = PROJECT / "runs/competition_methods.status.json"
COMPARISON = PROJECT / "runs/comparison_competition.json"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def fit(name):
    config = read_config(f"configs/{name}.yaml")
    run = project_path(config["output_root"]) / name
    state = read_json(run / "status.json")
    if run.exists() and read_json(run / "config.json") != dict(config, overfit=0):
        raise RuntimeError(f"Configuration mismatch: {run}")
    if state.get("state") == "complete":
        return run
    command = [sys.executable, "-u", "-m", "tigerseg.train"]
    if run.exists():
        if not (run / "last.pt").exists():
            raise RuntimeError(f"Incomplete run without resume checkpoint: {run}; preserve it and inspect the log")
        command += ["--resume", str(run / "last.pt")]
    else:
        command += ["--config", f"configs/{name}.yaml"]
    subprocess.run(command, cwd=PROJECT, check=True)
    return run


def assemble(member_names, ensemble_name):
    run = PROJECT / "runs" / ensemble_name
    provenance = []
    for name in member_names:
        path = PROJECT / "runs" / name / "best.pt"
        provenance.append({"name": name, "checkpoint": str(path), "sha256": file_hash(path)})
    if (run / "best.pt").exists():
        if read_json(run / "members.json") != provenance:
            raise RuntimeError(f"Ensemble members changed: {run}")
        return run
    payloads = [torch.load(item["checkpoint"], map_location="cpu", weights_only=False) for item in provenance]
    configs = [item["config"] for item in payloads]
    hashes = manifest_hashes(configs[0]["data_root"])
    if any(item["manifest_hashes"] != hashes or item["config"].get("overfit") for item in payloads):
        raise RuntimeError("Only official-split checkpoints with matching manifests may be ensembled")
    config = dict(configs[0], architecture="probability_ensemble", run_name=ensemble_name,
                  member_configs=configs, loss="ce", label_smoothing=0.0, overfit=0)
    model = build_model(config, pretrained=False)
    for model_member, payload in zip(model.members, payloads):
        model_member.load_state_dict(payload["model"], strict=True)
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "members.json", provenance)
    write_json(run / "config.json", config)
    atomic_save(run / "best.pt", {"model": model.state_dict(), "config": config, "epoch": 0,
                                  "member_epochs": [p["epoch"] for p in payloads],
                                  "manifest_hashes": hashes, "ensemble": "equal probability average"})
    write_json(run / "status.json", {"state": "assembled", "members": member_names})
    return run


def export_validation(run):
    output = run / "evaluation/validation"
    if output.exists() and read_json(output / "status.json").get("state") != "complete":
        backup = output.with_name("validation_incomplete_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        output.rename(backup)
    if not output.exists():
        subprocess.run([sys.executable, "-u", "-m", "tigerseg.evaluate", "--checkpoint", str(run / "best.pt"),
                        "--split", "validation", "--reconstruct", "--batch-size", "2"], cwd=PROJECT, check=True)
    metrics = read_json(output / "metrics.json")
    if metrics["checkpoint_sha256"] != file_hash(run / "best.pt"):
        raise RuntimeError(f"Validation export does not match checkpoint: {run}")
    return metrics


def result(run, method, metrics):
    return {"run_name": run.name, "method": method, "validation_miou": metrics["miou"],
            "validation_macro_dice": metrics["macro_dice"], "per_class": metrics["per_class"],
            "checkpoint": str(run / "best.pt")}


def main():
    (PROJECT / "runs").mkdir(exist_ok=True)
    with (PROJECT / "runs/competition_methods.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The competition-method suite is already running")
        torch.set_num_threads(8)
        old = read_json(PROJECT / "runs/comparison_extended.json")
        results = list(old) if isinstance(old, list) else []
        completed, members = [], []
        current = None
        try:
            for method, names, ensemble in GROUPS:
                for name in names:
                    current = name
                    write_json(STATUS, {"state": "training", "current_run": current, "completed": completed,
                                        "completed_members": members, "test_evaluated": False})
                    run = fit(name); members.append(name)
                current = ensemble or names[0]
                write_json(STATUS, {"state": "validation_export", "current_run": current,
                                    "completed": completed, "completed_members": members, "test_evaluated": False})
                selected_run = assemble(names, ensemble) if ensemble else run
                metrics = export_validation(selected_run)
                if ensemble:
                    write_json(selected_run / "best_validation.json", metrics)
                    write_json(selected_run / "status.json", {"state": "complete", "best_miou": metrics["miou"],
                                                              "members": names, "selection": "fixed equal probability mean"})
                results.append(result(selected_run, method, metrics))
                completed.append(current)
                write_json(COMPARISON, results)
            write_json(STATUS, {"state": "complete", "completed": completed, "completed_members": members,
                                "selected_on_validation": max(results, key=lambda r: r["validation_miou"]),
                                "test_evaluated": False})
        except BaseException as error:
            write_json(STATUS, {"state": "failed", "current_run": current, "completed": completed,
                                "completed_members": members, "error": repr(error), "test_evaluated": False})
            raise
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
