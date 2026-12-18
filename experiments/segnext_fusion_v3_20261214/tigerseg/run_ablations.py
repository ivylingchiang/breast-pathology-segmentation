"""Manually run controlled four-class ablations, sequentially; never evaluate Test."""
import argparse
import fcntl
import json
import subprocess
import sys

import numpy as np

from .common import CLASS_NAMES, PROJECT, project_path, read_config, write_json
from .run_competition_methods import export_validation

EFFICIENT = [
    "L0_efficientb0_ce_dice",
    "L1_efficientb0_ce_dice_stain",
    "L2_efficientb0_jaccard_stain",
    "L3_efficientb0_ce_dice_stain_sampling",
    "L4_efficientb0_jaccard_stain_sampling",
]
CORE = EFFICIENT + ["K_van_b2_upernet"]
MIT = ["M0_mit_b2_unet", "M1_mit_b3_unet"]
CONTEXT = ["P0_dualscale_resnet34_sameview", "P1_dualscale_resnet34_context2"]
RESEARCH = MIT + ["N_nnunet2d_pathology_adapt"] + CONTEXT + ["Q_convnext_tiny_unet", "R_segnext_small"]
REFINEMENT = ["S0_segnext_ce_dice", "S1_segnext_mild_sampling", "S2_segnext_hard_negatives",
              "S3_segnext_stain", "S4_segnext_context_sameview", "S5_segnext_context2"]
GROUPS = {"efficient": EFFICIENT, "van": ["K_van_b2_upernet"], "core": CORE,
          "mit": MIT, "nnunet": ["N_nnunet2d_pathology_adapt"], "context": CONTEXT,
          "convnext": ["Q_convnext_tiny_unet"], "segnext": ["R_segnext_small"],
          "research": RESEARCH, "segnext_refine": ["R_segnext_small"] + REFINEMENT,
          "segnext_priority": ["R_segnext_small"] + REFINEMENT[:3],
          "segnext_loss": ["R_segnext_small"] + REFINEMENT[:1],
          "segnext_stain": [REFINEMENT[0], REFINEMENT[3]],
          "segnext_context": [REFINEMENT[0]] + REFINEMENT[4:],
          "all": CORE + RESEARCH + REFINEMENT}


def class_coverage(metrics):
    """Expose all-zero prediction columns, which pixel accuracy can conceal."""
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    if cm.shape != (4, 4) or (cm < 0).any():
        raise ValueError("Expected a nonnegative four-class confusion matrix")
    true, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    return {
        "classes": {
            name: {"true_pixels": int(true[c]), "predicted_pixels": int(predicted[c]),
                   "true_positive_pixels": int(tp[c]),
                   "precision": float(tp[c] / predicted[c]) if predicted[c] else None,
                   "recall": float(tp[c] / true[c]) if true[c] else None}
            for c, name in enumerate(CLASS_NAMES)
        },
        "missing_predictions": [name for c, name in enumerate(CLASS_NAMES) if true[c] and not predicted[c]],
        "zero_true_positives": [name for c, name in enumerate(CLASS_NAMES) if true[c] and not tp[c]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="efficient")
    parser.add_argument("--resume", action="store_true", help="Skip completed runs and resume last.pt for interrupted runs")
    parser.add_argument("--list", action="store_true", help="Print configs only; no training, GPU access or output changes")
    parser.add_argument("--reconstruct", action="store_true", help="Also export Validation patch/ROI predictions for each run")
    args = parser.parse_args()
    names = GROUPS[args.group]
    if args.list:
        for name in names:
            cfg = read_config(f"configs/{name}.yaml")
            print(json.dumps({"config": f"configs/{name}.yaml", **cfg}, ensure_ascii=False))
        return
    output = PROJECT / "runs" / f"comparison_ablations_{args.group}.json"
    workflow = output.with_name(output.stem + ".workflow.status.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (PROJECT / "runs/ablations.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An ablation suite is already running")
        command = [sys.executable, "-u", "-m", "tigerseg.run_suite", "--configs", *names,
                   "--comparison-output", str(output)]
        if args.resume:
            command.append("--resume")
        write_json(workflow, {"state": "training", "configs": names, "test_evaluated": False})
        current = None
        try:
            subprocess.run(command, cwd=PROJECT, check=True)
            diagnostics = []
            for name in names:
                current = name
                config = read_config(f"configs/{name}.yaml")
                run = project_path(config["output_root"]) / name
                write_json(workflow, {"state": "validation_export" if args.reconstruct else "diagnostics",
                                      "current_run": name, "test_evaluated": False})
                metrics = export_validation(run) if args.reconstruct else json.loads((run / "best_validation.json").read_text())
                coverage = class_coverage(metrics)
                write_json(run / "class_coverage.json", coverage)
                diagnostics.append({"run_name": name, "miou": metrics["miou"], **coverage})
            report = output.with_name(output.stem + ".diagnostics.json")
            write_json(report, diagnostics)
            write_json(workflow, {"state": "complete", "completed": names, "test_evaluated": False,
                                  "models_with_missing_predictions": [r["run_name"] for r in diagnostics if r["missing_predictions"]],
                                  "comparison": str(output), "diagnostics": str(report)})
            print(f"Validation comparison: {output}\nClass coverage: {report}", flush=True)
        except BaseException as error:
            write_json(workflow, {"state": "failed", "current_run": current, "error": repr(error), "test_evaluated": False})
            raise


if __name__ == "__main__":
    main()
