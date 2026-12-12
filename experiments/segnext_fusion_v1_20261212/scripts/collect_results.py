"""Export auditable small results; never copy datasets, weights or probability caches.

Run with the experiment Conda Python, from an original completed workspace:
python scripts/collect_results.py --source /path/to/ML_Final
"""
import argparse
import csv
import gc
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


DEST = Path(__file__).resolve().parents[1]
CLASSES = ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def copy(source, target):
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import numpy as np
    import torch
    from tigerseg.common import manifest, manifest_hashes
    from tigerseg.models import build_model
    from tigerseg.fusion_gate import ExpertGate
    from tigerseg.prediction_cache import WEIGHTS
    from tigerseg.metrics import summarize
    torch.set_num_threads(2)
    output = DEST / "results"
    output.mkdir(exist_ok=True)
    counts_path = output / "parameter_counts.json"
    counts = read(counts_path) if counts_path.exists() else {}

    def parameters(config):
        # Parameters depend on construction, not optimizer/sampling/run names.
        keys = ["architecture", "encoder", "context_scale", "fusion_gate", "member_configs"]
        shape = {k: config[k] for k in keys if k in config}
        key = hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()
        if key not in counts:
            model = build_model(config, pretrained=False)
            counts[key] = {"construction": shape, "parameters": sum(p.numel() for p in model.parameters()),
                           "requires_grad_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
            del model
            gc.collect()
            write(counts_path, counts)
        return counts[key]["parameters"]

    rows = []
    roots = [p.parent for p in sorted((source / "runs").glob("*/config.json"))
             if re.match(r"^[A-Z][0-9]?_", p.parent.name)]
    roots += sorted((source / "runs/fusion_optimization_v1/exports").glob("*"))
    for run in roots:
        cfg = read(run / "config.json")
        if cfg.get("overfit"):
            continue
        metric_path = run / "evaluation/validation/metrics.json"
        if metric_path.exists():
            evaluation_status = metric_path.parent / "status.json"
            if not evaluation_status.exists() or read(evaluation_status).get("state") != "complete":
                continue
        if not metric_path.exists():
            metric_path = run / "best_validation.json"
        if not metric_path.exists():
            continue
        metrics = read(metric_path)
        if "confusion_matrix" in metrics:
            recomputed = summarize(np.asarray(metrics["confusion_matrix"], dtype=np.int64))
            assert abs(recomputed["miou"] - metrics["miou"]) < 1e-12, run
        history = run / "history.csv"
        records = list(csv.DictReader(history.open())) if history.exists() else []
        evaluated_epoch = metrics.get("epoch")
        best_epoch = int(max(records, key=lambda r: float(r["miou"]))["epoch"]) if records else None
        cm = np.array(metrics["confusion_matrix"])
        p = parameters(cfg)
        record = {"run": run.name, "family": "optimization" if run.parent.name == "exports" else "historical",
                  "architecture": cfg["architecture"], "encoder": cfg.get("encoder"), "seed": cfg.get("seed"),
                  "parameters": p, "members": len(cfg.get("member_configs", [cfg])),
                  "gate_parameters": sum(x.numel() for x in ExpertGate(WEIGHTS, cfg["fusion_gate"]["kind"]).parameters()) if cfg.get("fusion_gate") else 0,
                  "best_training_epoch": best_epoch, "packaged_epoch": evaluated_epoch,
                  "epochs_recorded": len(records), "miou": metrics["miou"], "macro_dice": metrics["macro_dice"],
                  "pixel_accuracy": metrics["pixel_accuracy"], "metric_source": str(metric_path.relative_to(source)),
                  "checkpoint_sha256": metrics.get("checkpoint_sha256"), "per_class": metrics["per_class"],
                  "dcis_precision": float(cm[2, 2] / cm[:, 2].sum()) if cm[:, 2].sum() else None,
                  "dcis_recall": float(cm[2, 2] / cm[2].sum()), "split": "validation", "test_evaluated": False}
        rows.append(record)
        target = output / "records" / run.name
        for name in ["config.json", "status.json", "best_validation.json", "history.csv", "class_coverage.json",
                     "checkpoint_provenance.json", "export_plan.json", "fusion_plan.json"]:
            copy(run / name, target / name)
        for name in ["metrics.json", "roi_metrics.json", "roi_metrics.csv", "status.json"]:
            copy(run / "evaluation/validation" / name, target / "evaluation/validation" / name)
        print(f"Collected {run.name}: {p:,} parameters, mIoU={metrics['miou']:.6f}", flush=True)
    write(output / "all_models.json", rows)
    fields = ["run", "family", "architecture", "encoder", "seed", "members", "parameters", "gate_parameters",
              "best_training_epoch", "epochs_recorded", "miou", "macro_dice", "pixel_accuracy", *[f"iou_{c}" for c in CLASSES],
              "dcis_precision", "dcis_recall", "metric_source", "checkpoint_sha256"]
    with (output / "all_models.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            flat = {k: row.get(k) for k in fields}
            flat.update({f"iou_{c}": row["per_class"][c]["iou"] for c in CLASSES})
            writer.writerow(flat)

    workflow = source / "runs/fusion_optimization_v1"
    for path in workflow.glob("*.json"):
        copy(path, output / "workflow" / path.name)
    for path in workflow.glob("plans/*.yaml"):
        copy(path, output / "workflow" / path.relative_to(workflow))
    for path in workflow.glob("scopes/*.json"):
        copy(path, output / "workflow" / path.relative_to(workflow))
    for pattern in ["H*_s*", "fold*", "gate_*_s*"]:
        for run in sorted(workflow.glob(pattern)):
            if not run.is_dir():
                continue
            for name in ["config.json", "status.json", "history.csv", "history.json", "provenance.json"]:
                copy(run / name, output / "workflow" / run.name / name)
    for name in ["comparison_seeds_S0_vs_S2.json", "comparison_fusion_specialists_v1.json", "comparison_fusion_specialists_v1.csv"]:
        copy(source / "runs" / name, output / name)
    for path in sorted((source / "output").glob("pretrained_weights*.json")):
        copy(path, output / "pretraining" / path.name)
    copy(source / "output/environment_check.json", output / "environment_original.json")
    caches = source / "output/fusion_optimization_v1"
    for relative in ["diagnostics/parity.json", "diagnostics/metrics.json", "diagnostics/cases.json",
                     "gate_baseline/metrics.json", "gate_baseline/cases.json", "oof/metadata.json", "oof/status.json",
                     "oof_calibration/metrics.json", "postprocess/C0/metrics.json", "postprocess/B3/metrics.json"]:
        copy(caches / relative, output / "diagnostics" / relative)
    for path in caches.glob("gates/*/cases.json"):
        copy(path, output / "diagnostics" / path.relative_to(caches))
    for path in caches.glob("gates/*/metrics.json"):
        copy(path, output / "diagnostics" / path.relative_to(caches))
    split_stats = {}
    for split in ["train", "validation", "test"]:
        _, patches = manifest("Tiger", split=split)
        _, rois = manifest("Tiger", kind="roi", split=split)
        split_stats[split] = {"patients": len({r["patient_id"] for r in patches}), "rois": len(rois), "patches": len(patches)}
        if split != "test":
            split_stats[split]["class_presence_patients_min64"] = {
                CLASSES[c]: len({r["patient_id"] for r in patches if int(r[f"class_{c}_pixels"]) >= 64})
                for c in range(4)}
        if split == "train":
            pixels = [sum(int(r[f"class_{c}_pixels"]) for r in patches) for c in range(4)]
            split_stats[split]["valid_pixel_counts"] = pixels
            split_stats[split]["valid_pixel_fractions"] = [x / sum(pixels) for x in pixels]
    write(output / "dataset_protocol.json", {"splits": split_stats, "manifest_sha256": manifest_hashes("Tiger"),
                                           "ignore_index": 255, "no_test_predictions_read": True})
    write(output / "collection_receipt.json", {"collected_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
          "source_workspace": str(source), "models": len(rows), "metric_units": "fractions 0..1 in JSON/CSV; percent in README",
          "parameter_definition": "sum(p.numel()) over instantiated PyTorch parameters; includes frozen expert weights; excludes buffers",
          "workflow": read(workflow / "workflow.status.json"), "test_evaluated": False})


if __name__ == "__main__":
    main()
