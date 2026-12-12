"""Manually assemble/evaluate frozen specialist ensembles on Validation only.

No optimizer, training entry point, Test inference or automatic weight search.
The resulting best.pt is self-contained and works with tigerseg.evaluate.
"""
import argparse
import csv
import fcntl
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from .common import CLASS_NAMES, PROJECT, manifest_hashes, project_path, write_json
from .fusion import ARCHITECTURE, fusion_layout
from .models import build_model
from .run_ablations import class_coverage
from .run_competition_methods import file_hash, read_json
from .train import atomic_save

DEFAULT_SUITE = "configs/fusion_specialists.yaml"


def simple_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
        raise ValueError(f"Expected a simple run/expert name, without path separators: {name!r}")
    return name


def load_suite(path):
    suite = yaml.safe_load(project_path(path).read_text())
    if not isinstance(suite, dict) or suite.get("schema_version") != 1:
        raise ValueError("Expected fusion suite schema_version: 1")
    simple_name(suite["suite_name"])
    experts, profiles = suite["experts"], suite["profiles"]
    if not isinstance(experts, dict) or not experts or not isinstance(profiles, dict) or not profiles:
        raise ValueError("A fusion suite needs nonempty experts and profiles mappings")
    all_members = []
    for name, expert in experts.items():
        simple_name(name)
        members = expert["members"]
        if not isinstance(members, list) or not members:
            raise ValueError(f"Expert {name} needs a nonempty members list")
        all_members.extend(simple_name(member) for member in members)
    if len(all_members) != len(set(all_members)):
        raise ValueError("A run may appear in only one expert group")
    for name, profile in profiles.items():
        simple_name(name)
        if name in all_members:
            raise ValueError("A fusion output cannot replace one of its members")
        weights = profile["weights"]
        if not isinstance(weights, dict) or not weights or set(weights) - set(experts):
            raise ValueError(f"Unknown or missing expert weights in {name}")
        # Validate numeric policy before loading any checkpoints or creating files.
        dummy = {"member_configs": [{"architecture": "unet"} for _ in weights],
                 "fusion_groups": [{"name": key, "members": [i], "temperature": experts[key].get("temperature", 1.0)}
                                   for i, key in enumerate(weights)],
                 "fusion_weights": list(weights.values())}
        fusion_layout(dummy)
    return suite


def plan_profile(suite, profile_name):
    profile = suite["profiles"][profile_name]
    members, configs, groups = [], [], []
    for expert_name in profile["weights"]:
        expert = suite["experts"][expert_name]
        indices = []
        for name in expert["members"]:
            run = PROJECT / "runs" / name
            if read_json(run / "status.json").get("state") != "complete":
                raise RuntimeError(f"Expert training is incomplete: {run}")
            path = run / "best.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            config = read_json(run / "config.json")
            if not config or config.get("overfit"):
                raise ValueError(f"Expert must be an official, non-debug run: {run}")
            indices.append(len(configs))
            configs.append(config)
            members.append({"name": name, "expert": expert_name, "checkpoint": str(path), "sha256": file_hash(path)})
        groups.append({"name": expert_name, "members": indices, "temperature": expert.get("temperature", 1.0)})
    roots = {str(project_path(c["data_root"])) for c in configs}
    if len(roots) != 1:
        raise ValueError("Expert data_root values must resolve to the same official dataset")
    scale = max(c.get("context_scale", 1) for c in configs)
    config = {"architecture": ARCHITECTURE, "run_name": profile_name, "data_root": roots.pop(),
              "context_scale": scale, "context_cache_rois": 2 if scale > 1 else 0,
              "amp": "bf16", "overfit": 0, "augment": False, "loss": "ce",
              "member_configs": configs, "fusion_groups": groups,
              "fusion_weights": list(profile["weights"].values())}
    fusion_layout(config)
    return {"schema_version": 1, "suite_name": suite["suite_name"], "run_name": profile_name,
            "description": profile.get("description", ""), "class_order": CLASS_NAMES,
            "config": config, "members": members, "manifest_hashes": manifest_hashes(config["data_root"]),
            "training_started": False, "test_evaluated": False,
            "selection_protocol": "Fixed policies compared on official Validation; no learned meta-model or automatic search."}


def assemble_profile(plan, resume=False):
    run = PROJECT / "runs" / plan["run_name"]
    if run.exists():
        if not resume:
            raise RuntimeError(f"Output exists: {run}; use --resume or choose a new profile name")
        if read_json(run / "fusion_plan.json") != plan:
            raise RuntimeError(f"Fusion policy/configuration/member hashes changed: {run}; choose a new profile name")
        if (run / "best.pt").exists():
            provenance = read_json(run / "checkpoint_provenance.json")
            if provenance.get("sha256") != file_hash(run / "best.pt"):
                raise RuntimeError(f"Fusion checkpoint is missing provenance or has changed: {run}")
            return run
    model = build_model(plan["config"], pretrained=False)
    epochs = []
    for member, config, source in zip(model.members, plan["config"]["member_configs"], plan["members"]):
        path = Path(source["checkpoint"])
        # Detect changes since planning, including during a resumed workflow.
        if file_hash(path) != source["sha256"]:
            raise RuntimeError(f"Expert checkpoint changed during assembly: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["config"] != config or payload.get("manifest_hashes") != plan["manifest_hashes"]:
            raise RuntimeError(f"Expert checkpoint/config/dataset manifest mismatch: {path}")
        member.load_state_dict(payload["model"], strict=True)
        epochs.append(payload["epoch"])
        del payload
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "fusion_plan.json", plan)
    write_json(run / "config.json", plan["config"])
    write_json(run / "members.json", plan["members"])
    write_json(run / "status.json", {"state": "assembling", "training_started": False, "test_evaluated": False})
    atomic_save(run / "best.pt", {"model": model.state_dict(), "config": plan["config"], "epoch": 0,
                                  "member_epochs": epochs, "manifest_hashes": plan["manifest_hashes"],
                                  "fusion_plan": plan, "training_started": False})
    write_json(run / "checkpoint_provenance.json", {"sha256": file_hash(run / "best.pt")})
    write_json(run / "status.json", {"state": "assembled", "training_started": False, "test_evaluated": False})
    return run


def export_validation(run, *, reconstruct=False, batch_size=1, workers=2, device="cuda", offload_members=False):
    output = run / "evaluation/validation"
    checkpoint_hash = file_hash(run / "best.pt")
    if output.exists() and read_json(output / "status.json").get("state") != "complete":
        backup = output.with_name("validation_incomplete_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        output.rename(backup)
    if not output.exists():
        command = [sys.executable, "-u", "-m", "tigerseg.evaluate", "--checkpoint", str(run / "best.pt"),
                   "--split", "validation", "--batch-size", str(batch_size), "--workers", str(workers), "--device", device]
        if reconstruct:
            command.append("--reconstruct")
        if offload_members:
            command.append("--offload-members")
        subprocess.run(command, cwd=PROJECT, check=True)
    metrics = read_json(output / "metrics.json")
    if metrics.get("checkpoint_sha256") != checkpoint_hash or metrics.get("split") != "validation":
        raise RuntimeError(f"Validation predictions do not match this frozen checkpoint: {run}")
    if reconstruct and not (output / "roi_metrics.json").exists():
        from .evaluate import reconstruct as reconstruct_rois
        config = read_json(run / "config.json")
        reconstruct_rois(config["data_root"], "validation", output, torch.tensor(metrics["confusion_matrix"], dtype=torch.int64))
    write_json(run / "best_validation.json", metrics)
    write_json(run / "class_coverage.json", class_coverage(metrics))
    write_json(run / "status.json", {"state": "complete", "best_miou": metrics["miou"],
                                     "training_started": False, "test_evaluated": False})
    return metrics


def write_comparison(suite, plans, report_path):
    # Running --profiles one at a time must still yield a useful combined table.
    known = {plan["run_name"]: plan for plan in plans}
    for name in suite["profiles"]:
        if name not in known and (PROJECT / "runs" / name / "fusion_plan.json").exists():
            try:
                known[name] = plan_profile(suite, name)
            except (RuntimeError, ValueError, FileNotFoundError):
                continue  # A stale/absent optional profile is not a current result.
    rows, roi_scores, baselines = [], {}, []
    for name in suite["profiles"]:
        if name not in known:
            continue
        plan = known[name]
        run = PROJECT / "runs" / plan["run_name"]
        if read_json(run / "fusion_plan.json") != plan or read_json(run / "status.json").get("state") != "complete":
            continue
        metrics = read_json(run / "best_validation.json")
        rows.append({"run_name": run.name, "miou": metrics["miou"], "macro_dice": metrics["macro_dice"],
                     "per_class": metrics["per_class"], "coverage": class_coverage(metrics),
                     "expert_weights": {g["name"]: w for g, w in zip(plan["config"]["fusion_groups"], plan["config"]["fusion_weights"])},
                     "checkpoint": str(run / "best.pt")})
        scores = read_json(run / "evaluation/validation/roi_metrics.json")
        if scores:
            roi_scores[run.name] = {r["roi_id"]: r for r in scores}
    # Seed runs are reference rows, not a substitute for evaluating their mean probabilities.
    for expert_name, expert in suite["experts"].items():
        for name in expert["members"]:
            run = PROJECT / "runs" / name
            metrics = read_json(run / "evaluation/validation/metrics.json")
            if metrics and (run / "best.pt").is_file() and metrics.get("checkpoint_sha256") == file_hash(run / "best.pt"):
                baselines.append({"expert": expert_name, "run_name": name, "miou": metrics["miou"],
                                  "per_class": metrics["per_class"], "coverage": class_coverage(metrics)})
                scores = read_json(run / "evaluation/validation/roi_metrics.json")
                if scores:
                    roi_scores[name] = {r["roi_id"]: r for r in scores}
    write_json(report_path, {"suite_name": suite["suite_name"], "class_order": CLASS_NAMES,
                            "profiles": rows, "individual_model_references": baselines,
                            "selected_on_validation": max(rows, key=lambda r: r["miou"])["run_name"] if rows else None,
                            "training_started": False, "test_evaluated": False})
    csv_path = report_path.with_suffix(".csv")
    fields = ["run_name", "miou", "macro_dice"] + [f"{name}_{metric}" for name in CLASS_NAMES for metric in ["iou", "precision", "recall"]]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fields[:3]}
            for name in CLASS_NAMES:
                flat[f"{name}_iou"] = row["per_class"][name]["iou"]
                for metric in ["precision", "recall"]:
                    flat[f"{name}_{metric}"] = row["coverage"]["classes"][name][metric]
            writer.writerow(flat)
    if roi_scores:
        with report_path.with_name(report_path.stem + ".cases.csv").open("w", newline="") as stream:
            fields = ["roi_id", "patient_id"] + list(roi_scores)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for roi_id in sorted(set().union(*(scores.keys() for scores in roi_scores.values()))):
                sample = next(scores[roi_id] for scores in roi_scores.values() if roi_id in scores)
                writer.writerow({"roi_id": roi_id, "patient_id": sample["patient_id"],
                                 **{name: scores.get(roi_id, {}).get("miou") for name, scores in roi_scores.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=DEFAULT_SUITE)
    parser.add_argument("--profiles", nargs="+", help="Subset of run names in the suite")
    parser.add_argument("--list", action="store_true", help="Print policy only; no GPU, checkpoint assembly or output changes")
    parser.add_argument("--resume", action="store_true", help="Reuse only identical plans/checkpoints and completed Validation exports")
    parser.add_argument("--assemble-only", action="store_true", help="Build self-contained checkpoints on CPU; do not predict")
    parser.add_argument("--reconstruct", action="store_true", help="Export Validation ROI masks, metrics and comparison previews")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--offload-members", action="store_true", help="Move each expert to GPU only during its forward pass; slower, less GPU memory")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size >= 1 and workers >= 0 are required")
    try:
        suite = load_suite(args.suite)
        names = args.profiles or list(suite["profiles"])
        if len(names) != len(set(names)) or set(names) - set(suite["profiles"]):
            raise ValueError("Choose distinct profile names listed in the suite")
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if args.list:
        print(json.dumps({**suite, "profiles": {name: suite["profiles"][name] for name in names}}, indent=2, ensure_ascii=False))
        return
    torch.set_num_threads(8)
    (PROJECT / "runs").mkdir(exist_ok=True)
    report = PROJECT / "runs" / f"comparison_fusion_{suite['suite_name']}.json"
    status = report.with_name(report.stem + ".status.json")
    with (PROJECT / "runs/ablations.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another ablation/seed/fusion suite is already running")
        current, completed = None, []
        try:
            # Preflight every requested plan before creating any run outputs.
            plans = [plan_profile(suite, name) for name in names]
            for plan in plans:
                run = PROJECT / "runs" / plan["run_name"]
                if run.exists() and (not args.resume or read_json(run / "fusion_plan.json") != plan):
                    raise RuntimeError(f"Existing output requires --resume with an identical plan: {run}")
            for plan in plans:
                current = plan["run_name"]
                write_json(status, {"state": "assembling", "current_run": current, "completed": completed,
                                    "training_started": False, "test_evaluated": False})
                run = assemble_profile(plan, resume=args.resume)
                print(f"Frozen fusion checkpoint: {run / 'best.pt'}", flush=True)
                if not args.assemble_only:
                    write_json(status, {"state": "validation_export", "current_run": current, "completed": completed,
                                        "training_started": False, "test_evaluated": False})
                    metrics = export_validation(run, reconstruct=args.reconstruct, batch_size=args.batch_size,
                                                workers=args.workers, device=args.device, offload_members=args.offload_members)
                    print(f"{current}: Validation mIoU={metrics['miou']:.6f}", flush=True)
                completed.append(current)
                write_comparison(suite, plans, report)
            write_json(status, {"state": "assembled" if args.assemble_only else "complete", "completed": completed,
                                "comparison": str(report), "training_started": False, "test_evaluated": False})
        except BaseException as error:
            write_json(status, {"state": "failed", "current_run": current, "completed": completed,
                                "error": repr(error), "training_started": False, "test_evaluated": False})
            raise


if __name__ == "__main__":
    main()
