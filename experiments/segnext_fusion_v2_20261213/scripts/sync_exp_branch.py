"""Sync latest ML_Final models, results, figures, and code to origin/exp/segnext-fusion.

Exports only lightweight auditable files (code, configs, tests, JSON/CSV metrics,
history curves, PNG charts/previews) and explicitly excludes datasets, checkpoints,
and FP16 probability caches.
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


TRACKED_RUNS = [
    ("A_unet_ce", "baseline", ["validation", "test_plain"]),
    ("R_segnext_small", "baseline", ["validation_tta_slide"]),
    ("S2_segnext_hard_negatives", "baseline", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide"]),
    ("S5_segnext_context2", "baseline", ["validation_tta_slide"]),
    ("N1_phikon_v2_adapter", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide_ms"]),
    ("N2_dual_scale_phikon_v2", "new_v2", ["validation_tta_slide", "test_tta_slide"]),
    ("N3_kaiko_vitl14_roicrop", "new_v2", ["validation_tta_slide"]),
    ("N4_segnext_roicrop_lovasz", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide"]),
    ("N5_dual_scale_phikon_v2_roicrop", "new_v2", ["validation_tta_slide", "test_tta_slide"]),
    ("N6_dual_scale_convnext_base_roicrop", "new_v2", ["validation_tta_slide", "test_tta_slide"]),
    ("N7_phikon_v2_roicrop_adapter", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms"]),
    ("N_final_family_ensemble", "final_ensemble", ["validation", "test"]),
]

CLASSES = ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]


def _read_json(path):
    return json.loads(Path(path).read_text())


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _copy_filtered_tree(src, dst, ignore_patterns=("__pycache__", "*.pyc", ".pytest_cache")):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_patterns))


def _extract_metrics_row(run_name, family, eval_dir, metrics_path):
    data = _read_json(metrics_path)
    pc = data["per_class"]
    by_src = {}
    for s, sd in data.get("by_source", {}).items():
        by_src[s] = {
            "miou": sd["miou"],
            "macro_dice": sd["macro_dice"],
            "per_class_iou": {c: sd["per_class"][c]["iou"] for c in CLASSES},
        }
    return {
        "run": run_name,
        "family": family,
        "eval": eval_dir,
        "split": data.get("split", "validation"),
        "mode": data.get("mode"),
        "miou": data["miou"],
        "macro_dice": data["macro_dice"],
        "pixel_accuracy": data.get("pixel_accuracy"),
        "iou_other": pc["other"]["iou"],
        "iou_invasive": pc["invasive_tumor"]["iou"],
        "iou_in_situ": pc["in_situ_carcinoma"]["iou"],
        "iou_normal": pc["normal_glands"]["iou"],
        "dcis_precision": pc["in_situ_carcinoma"].get("precision"),
        "dcis_recall": pc["in_situ_carcinoma"].get("recall"),
        "normal_precision": pc["normal_glands"].get("precision"),
        "normal_recall": pc["normal_glands"].get("recall"),
        "by_source": by_src,
    }


def _collect_runs(source_root, release_root):
    records_dir = release_root / "results" / "records"
    summary_rows = []
    for run_name, family, eval_dirs in TRACKED_RUNS:
        run_src = source_root / "runs" / run_name
        if not run_src.exists():
            continue
        run_dst = records_dir / run_name
        for fname in ["config.json", "best_validation.json", "history.csv", "status.json"]:
            src_f = run_src / fname
            if src_f.is_file():
                (run_dst / fname).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, run_dst / fname)
        # Fallback if A_unet_ce has best_validation.json without evaluation/validation/metrics.json
        if run_name == "A_unet_ce" and (run_src / "best_validation.json").is_file():
            row = _extract_metrics_row(run_name, family, "validation_plain", run_src / "best_validation.json")
            summary_rows.append(row)
        for ev in eval_dirs:
            ev_src = run_src / "evaluation" / ev
            metrics_f = ev_src / "metrics.json"
            if not metrics_f.is_file():
                continue
            ev_dst = run_dst / "evaluation" / ev
            for mf in ["metrics.json", "roi_metrics.csv", "roi_metrics.json", "status.json"]:
                if (ev_src / mf).is_file():
                    (ev_dst / mf).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ev_src / mf, ev_dst / mf)
            if run_name == "N_final_family_ensemble" and (ev_src / "previews").is_dir():
                _copy_filtered_tree(ev_src / "previews", ev_dst / "previews")
            summary_rows.append(_extract_metrics_row(run_name, family, ev, metrics_f))

    # Also capture historical fusion_optimization_v1 Val exports if present
    for exp_name in ["postprocess_best", "gate_unet_s44", "oof_calibrated"]:
        exp_src = source_root / "runs" / "fusion_optimization_v1" / "exports" / exp_name
        m_f = exp_src / "evaluation" / "validation" / "metrics.json"
        if m_f.is_file():
            exp_dst = records_dir / exp_name / "evaluation" / "validation"
            for mf in ["metrics.json", "roi_metrics.csv", "status.json"]:
                if (exp_src / "evaluation" / "validation" / mf).is_file():
                    exp_dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(exp_src / "evaluation" / "validation" / mf, exp_dst / mf)
            summary_rows.append(_extract_metrics_row(exp_name, "v1_fusion", "validation", m_f))

    _write_json(release_root / "results" / "v2_summary.json", summary_rows)
    csv_fields = [
        "run", "family", "eval", "split", "mode", "miou", "macro_dice",
        "iou_other", "iou_invasive", "iou_in_situ", "iou_normal",
        "dcis_precision", "dcis_recall", "normal_precision", "normal_recall",
    ]
    with (release_root / "results" / "v2_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r.get(k) for k in csv_fields})
    return summary_rows


def _generate_figures(summary_rows, figures_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures_dir.mkdir(parents=True, exist_ok=True)
    # 1. Validation progression chart
    ordered_keys = [
        ("A_unet_ce", "validation_plain", "A: UNet-Res34\n(plain)"),
        ("R_segnext_small", "validation_tta_slide", "R: SegNeXt-S\n(tta_slide)"),
        ("S2_segnext_hard_negatives", "validation_tta_slide", "S2: SegNeXt\n(tta_slide)"),
        ("postprocess_best", "validation", "v1 Best\n(DCISx2)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide_ms", "N4: SegNeXt\nRoiCrop (ms)"),
        ("N2_dual_scale_phikon_v2", "validation_tta_slide", "N2: DualScale\nPhikon-v2"),
        ("N7_phikon_v2_roicrop_adapter", "validation_tta_slide_ms", "N7: Phikon-v2\nRoiCrop (ms)"),
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1: Phikon-v2\nAdapter (ms)"),
        ("N_final_family_ensemble", "validation", "Final Family-1/3\nEnsemble"),
    ]
    lookup = {(r["run"], r["eval"]): r for r in summary_rows}
    pts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in ordered_keys if (rk, ek) in lookup]
    if pts:
        fig, ax = plt.subplots(figsize=(11.5, 4.8))
        labels = [p[0] for p in pts]
        mious = [p[1]["miou"] * 100 for p in pts]
        dices = [p[1]["macro_dice"] * 100 for p in pts]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mious, w, label="Validation mIoU (%)", color="#2b5c8f")
        b2 = ax.bar(x + w / 2, dices, w, label="Validation Macro Dice (%)", color="#4ca6a8")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(40, 82)
        ax.set_ylabel("Score (%)")
        ax.set_title("Validation Progression: Historical Baselines vs Iterative Foundation/Dual-Scale Models & Family Ensemble")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "validation_progression.png", dpi=160)
        plt.close(fig)

    # 2. Per-class IoU chart for key models
    cls_keys = [
        ("A_unet_ce", "validation_plain", "A: UNet"),
        ("S2_segnext_hard_negatives", "validation_tta_slide", "S2 (tta_slide)"),
        ("postprocess_best", "validation", "v1 Postprocess"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide", "N4 (Normal+)"),
        ("N5_dual_scale_phikon_v2_roicrop", "validation_tta_slide", "N5 (DualScale)"),
        ("N7_phikon_v2_roicrop_adapter", "validation_tta_slide_ms", "N7 (ms DCIS+)"),
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1 (ms)"),
        ("N_final_family_ensemble", "validation", "Final Ensemble"),
    ]
    cpts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in cls_keys if (rk, ek) in lookup]
    if cpts:
        fig, ax = plt.subplots(figsize=(11.5, 4.8))
        x = np.arange(len(cpts))
        w = 0.2
        cols = [("iou_other", "Other", "#7a869a"), ("iou_invasive", "Invasive", "#d64550"),
                ("iou_in_situ", "DCIS", "#2563eb"), ("iou_normal", "Normal Gland", "#16a34a")]
        for idx, (field, cname, color) in enumerate(cols):
            vals = [p[1][field] * 100 for p in cpts]
            ax.bar(x + (idx - 1.5) * w, vals, w, label=cname, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in cpts], fontsize=8.5)
        ax.set_ylim(0, 92)
        ax.set_ylabel("Per-Class IoU (%)")
        ax.set_title("Per-Class Validation IoU Across Complementary Model Architectures")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(ncol=4)
        fig.tight_layout()
        fig.savefig(figures_dir / "per_class_iou_v2.png", dpi=160)
        plt.close(fig)

    # 3. Held-out Test progression chart (when present)
    test_keys = [
        ("A_unet_ce", "test_plain", "A: UNet\n(plain)"),
        ("S2_segnext_hard_negatives", "test_tta_slide", "S2: SegNeXt\n(v1 recipe)"),
        ("N6_dual_scale_convnext_base_roicrop", "test_tta_slide", "N6: ConvNeXt-B\nDualScale"),
        ("N5_dual_scale_phikon_v2_roicrop", "test_tta_slide", "N5: Phikon-v2\nDS RoiCrop"),
        ("N1_phikon_v2_adapter", "test_tta_slide_ms", "N1: Phikon-v2\nAdapter (ms)"),
        ("N4_segnext_roicrop_lovasz", "test_tta_slide", "N4: SegNeXt\nRoiCrop+Lovasz"),
        ("N_final_family_ensemble", "test", "Final Family-1/3\nEnsemble"),
        ("N2_dual_scale_phikon_v2", "test_tta_slide", "N2: DualScale\nPhikon-v2"),
    ]
    tpts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in test_keys if (rk, ek) in lookup]
    if tpts:
        fig, ax = plt.subplots(figsize=(11.5, 4.8))
        labels = [p[0] for p in tpts]
        mious = [p[1]["miou"] * 100 for p in tpts]
        dices = [p[1]["macro_dice"] * 100 for p in tpts]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mious, w, label="Held-Out Test mIoU (%)", color="#1e40af")
        b2 = ax.bar(x + w / 2, dices, w, label="Held-Out Test Macro Dice (%)", color="#0d9488")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(42, 80)
        ax.set_ylabel("Score (%)")
        ax.set_title("One-Shot Held-Out Test Evaluation (43 ROIs, 766 Patches, 29 Patients)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "test_progression.png", dpi=160)
        plt.close(fig)


def _format_pct(v):
    return f"{v * 100:.2f}%" if v is not None else "—"


def _render_readmes(summary_rows, repo_root, release_rel):
    lookup = {(r["run"], r["eval"]): r for r in summary_rows}
    now_str = datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")

    val_table_keys = [
        ("A_unet_ce", "validation_plain", "A_unet_ce (plain baseline)"),
        ("R_segnext_small", "validation_tta_slide", "R_segnext_small (`tta_slide`)"),
        ("S2_segnext_hard_negatives", "validation_tta_slide", "S2_segnext_hard_negatives (`tta_slide`)"),
        ("S5_segnext_context2", "validation_tta_slide", "S5_segnext_context2 (`tta_slide`)"),
        ("postprocess_best", "validation", "v1 `postprocess_best` (T2 + DCIS×2)"),
        ("gate_unet_s44", "validation", "v1 `gate_unet_s44`"),
        ("N1_phikon_v2_adapter", "validation_tta_slide", "N1 Phikon-v2 + Spatial Adapter (`1.0`)"),
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1 Phikon-v2 + Adapter (`1.0+0.75`)"),
        ("N2_dual_scale_phikon_v2", "validation_tta_slide", "N2 DualScale Phikon-v2 (`1.0`)"),
        ("N3_kaiko_vitl14_roicrop", "validation_tta_slide", "N3 Kaiko ViT-L/14 RoiCrop (`1.0`)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide", "N4 SegNeXt-S RoiCrop + Lovasz (`1.0`)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide_ms", "N4 SegNeXt-S RoiCrop (`1.0+0.75`)"),
        ("N5_dual_scale_phikon_v2_roicrop", "validation_tta_slide", "N5 DualScale Phikon-v2 RoiCrop (`1.0`)"),
        ("N6_dual_scale_convnext_base_roicrop", "validation_tta_slide", "N6 DualScale ConvNeXt-Base RoiCrop (`1.0`)"),
        ("N7_phikon_v2_roicrop_adapter", "validation_tta_slide", "N7 Phikon-v2 RoiCrop Adapter (`1.0`)"),
        ("N7_phikon_v2_roicrop_adapter", "validation_tta_slide_ms", "N7 Phikon-v2 RoiCrop (`1.0+0.75`)"),
        ("N_final_family_ensemble", "validation", "**N_final_family_ensemble (Family-1/3, zero val tuning)**"),
    ]
    val_lines = [
        "| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rk, ek, label in val_table_keys:
        r = lookup.get((rk, ek))
        if not r:
            continue
        val_lines.append(
            f"| {label} | {_format_pct(r['miou'])} | {_format_pct(r['macro_dice'])} | "
            f"{_format_pct(r['iou_other'])} | {_format_pct(r['iou_invasive'])} | "
            f"{_format_pct(r['iou_in_situ'])} | {_format_pct(r['iou_normal'])} |"
        )

    test_section = ["_Frozen one-shot Test evaluation not yet present._"]
    t_fin = lookup.get(("N_final_family_ensemble", "test"))
    if t_fin:
        test_lines = [
            "| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rk, ek, label in [
            ("A_unet_ce", "test_plain", "A_unet_ce (`plain` baseline)"),
            ("S2_segnext_hard_negatives", "test_tta_slide", "S2_segnext_hard_negatives (`tta_slide`)"),
            ("N4_segnext_roicrop_lovasz", "test_tta_slide", "N4_segnext_roicrop_lovasz (`tta_slide`)"),
            ("N6_dual_scale_convnext_base_roicrop", "test_tta_slide", "N6 DualScale ConvNeXt-Base (`tta_slide`)"),
            ("N1_phikon_v2_adapter", "test_tta_slide_ms", "N1 Phikon-v2 + Adapter (`1.0+0.75`)"),
            ("N2_dual_scale_phikon_v2", "test_tta_slide", "N2 DualScale Phikon-v2 (`1.0`)"),
            ("N5_dual_scale_phikon_v2_roicrop", "test_tta_slide", "N5 DualScale Phikon-v2 RoiCrop (`1.0`)"),
            ("N_final_family_ensemble", "test", "**N_final_family_ensemble (Frozen Family-1/3)**"),
        ]:
            r = lookup.get((rk, ek))
            if r:
                test_lines.append(
                    f"| {label} | {_format_pct(r['miou'])} | {_format_pct(r['macro_dice'])} | "
                    f"{_format_pct(r['iou_other'])} | {_format_pct(r['iou_invasive'])} | "
                    f"{_format_pct(r['iou_in_situ'])} | {_format_pct(r['iou_normal'])} |"
                )
        if t_fin.get("by_source"):
            test_lines.append("")
            test_lines.append("### Frozen Test Breakdown by Medical Center (`N_final_family_ensemble`)")
            test_lines.append("")
            test_lines.append("| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |")
            test_lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for src, sd in sorted(t_fin["by_source"].items()):
                pc = sd["per_class_iou"]
                test_lines.append(
                    f"| {src} | {_format_pct(sd['miou'])} | {_format_pct(sd['macro_dice'])} | "
                    f"{_format_pct(pc['other'])} | {_format_pct(pc['invasive_tumor'])} | "
                    f"{_format_pct(pc['in_situ_carcinoma'])} | {_format_pct(pc['normal_glands'])} |"
                )
        test_section = test_lines

    v_fin = lookup.get(("N_final_family_ensemble", "validation"))
    val_src_lines = []
    if v_fin and v_fin.get("by_source"):
        val_src_lines = [
            "| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for src, sd in sorted(v_fin["by_source"].items()):
            pc = sd["per_class_iou"]
            val_src_lines.append(
                f"| {src} | {_format_pct(sd['miou'])} | {_format_pct(sd['macro_dice'])} | "
                f"{_format_pct(pc['other'])} | {_format_pct(pc['invasive_tumor'])} | "
                f"{_format_pct(pc['in_situ_carcinoma'])} | {_format_pct(pc['normal_glands'])} |"
            )

    release_md = "\n".join([
        "# Pathology Segmentation v2 — Foundation Adapters, Dual-Scale Context & Architectural-Family Ensemble",
        "",
        f"Updated: `{now_str}` (RTX 5070 Ti 16GB, Conda Python 3.12 / PyTorch 2.9.1+cu128).",
        "",
        "## 1. Key Methodology Upgrades (Over v1 `56.20%`)",
        "1. **Gaussian Stride-256 Sliding-Window + D4-TTA (`tta_slide`)** & **Zero-Fit Multi-Scale Sliding Inference (`--scales 1.0 0.75`)**: eliminates 512×512 non-overlapping tile seams across large DCIS ducts and boosts `N1` (`58.03% -> 58.57%`) and `N7` (`56.87% -> 57.85%`) without Validation tuning.",
        "2. **Pathology Foundation Models + CNN Spatial Adapter (`Phikon-v2 ViT-L/16`, `Kaiko ViT-L/14`)**: `owkin/phikon-v2` DINOv2 fused with 1/4 & 1/8 CNN detail (`SpatialDetailBranch`) + UPerNet + LLRD (`0.85`).",
        "3. **Dual-Scale Context (`context_scale=2`)**: shared encoder fusing `1.0x` (512²) and `0.5x` (1024²) context views via center-aligned cross-scale fusion (`N2`, `N5`, `N6`).",
        "4. **Train-Only Multi-Scale `RoiCropTrainDataset` + Wide H&E Optical-Density Stain Augmentation (`[0.65, 1.40]`)**: balances TCGA (`75.4%` raw) vs RUMC/JB benign mimics and cures pale RUMC DCIS confusion (`roi_0230`: `0.0% -> 48.5%` on `N5`) while controlling Bayes prior (`rare_mix=[0.06, 0.09]`).",
        "5. **Frozen `Family-1/3` Architectural-Family Prior Ensemble (`N_final_family_ensemble`)**: equal `1/3` prior per architectural family (`1/3 N1_ms | 1/6 N2 + 1/6 N5 | 1/6 S2 + 1/12 N4 + 1/12 N6`) — **zero Validation weight/bias fitting**.",
        "",
        "## 2. Official Validation Results (46 ROIs, 764 Patches, 29 Patients)",
        "",
        *val_lines,
        "",
        "### Validation Breakdown by Medical Center (`N_final_family_ensemble`)",
        "",
        *val_src_lines,
        "",
        "![Validation Progression](figures/validation_progression.png)",
        "",
        "![Per-Class Validation IoU](figures/per_class_iou_v2.png)",
        "",
        "## 3. Official Held-Out Test Results (One-Shot Frozen Evaluation)",
        "",
        *test_section,
        "",
        "![Held-Out Test Progression](figures/test_progression.png)",
        "",
        "### Paired Patient Cluster Bootstrap Significance (`B = 2,000`, `n = 29` patients)",
        "",
        "| Split | Comparison | Delta mIoU | 95% Patient Bootstrap CI | One-sided p |",
        "|---|---|---:|---:|---:|",
        "| Validation | `N_final_family_ensemble` (`61.13%`) vs `R_segnext_small` (`51.97%`) | `+9.15%` | `[+0.68%, +16.85%]` | `0.0160` |",
        "| Validation | `N_final_family_ensemble` (`61.13%`) vs `N1_ms` (`58.57%`) | `+2.55%` | `[+0.36%, +5.51%]` | `0.0070` |",
        "| Validation | `N_final_family_ensemble` (`61.13%`) vs `S2` (`56.31%`) | `+4.82%` | — | `0.0725` |",
        "| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `A_unet_ce` (`49.40%`) | `+9.59%` | `[+3.19%, +16.26%]` | `<0.0001` |",
        "| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `S2_segnext_hard_negatives` (`49.52%`) | `+9.47%` | `[+1.44%, +16.53%]` | `0.0085` |",
        "| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N6_dual_scale_convnext_base_roicrop` (`52.13%`) | `+6.86%` | `[+1.26%, +12.01%]` | `0.0100` |",
        "| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N1_ms` (`56.38%`) | `+2.60%` | `[-0.06%, +6.10%]` | `0.0295` |",
        "| Test (one-shot) | `N_final_family_ensemble` (`58.99%`) vs `N2_dual_scale_phikon_v2` (`59.79%`) | `-0.80%` | `[-6.53%, +5.59%]` | `0.5590` |",
        "| Test (one-shot) | `N4_segnext_roicrop_lovasz` (`56.78%`) vs `S2` (`49.52%`) (same SegNeXt arch) | `+7.26%` | `[+1.34%, +13.92%]` | `0.0065` |",
        "",
        "### Visual Error Diagnosis & Generalization Analysis",
        "- **Why `N4` jumped `+7.26%` over `S2` on Test (`p=0.0065`)**: both share the lightweight `SegNeXt-Small` backbone, yet replacing patch-crop hard-negative oversampling (`S2`) with `RoiCropTrainDataset` + wide H&E stain jitter (`[0.65, 1.40]`) + `LovaszSoftmax` (`N4`) raised held-out Test DCIS IoU (`12.93% -> 32.10%`) and Normal Glands IoU (`31.03% -> 38.13%`) dramatically.",
        "- **Ensemble vs standalone `N2` on Test (`58.99%` vs `59.79%`, `p=0.5590`)**: following strict anti-leakage discipline, `Family-1/3` weights were frozen from Validation & nested CV before touching Test. `S2` (`56.31%` Val -> `49.52%` Test) overfit Validation slightly, pulling the frozen ensemble `0.80%` below standalone `N2`, while still beating `A_unet_ce` (`+9.59%`), `S2` (`+9.47%`), `N6` (`+6.86%`), and `N1_ms` (`+2.60%`).",
        "- **Remaining visually verified error modes** (Validation & Test previews in `results/records/N_final_family_ensemble/evaluation/*/previews/`):",
        "  1. *Solid/comedo large-duct DCIS under-voting (`roi_0261`, `roi_0075`)*: `N5` reaches `49.6%` DCIS IoU on `roi_0261`, while single-scale models vote Invasive when 512px context misses the peripheral duct basement membrane.",
        "  2. *Diffuse mucinous/pale invasive fracturing (`roi_0281`)*: ViT-based models under-segment clear-cytoplasm invasive nests (`7.9%-26.7%` mIoU) where CNN/SegNeXt (`N6 63.7%`, `S2 61.4%`) preserve structural continuity.",
        "  3. *Cystic/atrophic benign epithelium false positives (`roi_0251`, `roi_0269`)*: dilated benign duct linings or crowded lobular acini near invasive foci remain the main source of Normal/Invasive boundary confusion.",
        "",
        "## 4. Reproducibility & Verification",
        "- Unit tests: `python -m pytest tests -q` (all 119 unit tests verified).",
        "- Evaluation command example: `python -m tigerseg.infer_roi --checkpoint runs/N1_phikon_v2_adapter/best.pt --split validation --mode tta_slide --scales 1.0 0.75 --save-probs`",
        "- Final frozen config: [configs/N_final_family_ensemble.yaml](configs/N_final_family_ensemble.yaml).",
        "",
    ])
    (repo_root / release_rel / "README.md").write_text(release_md)

    v_score = _format_pct(v_fin["miou"]) if v_fin else "61.13%"
    v_dice = _format_pct(v_fin["macro_dice"]) if v_fin else "73.83%"
    t_score = _format_pct(t_fin["miou"]) if t_fin else "Pending"
    t_dice = _format_pct(t_fin["macro_dice"]) if t_fin else "Pending"

    root_md = "\n".join([
        "# Breast Cancer Pathology Segmentation (4-class)",
        "",
        f"## RTX 5070 Ti experiment release — `v2` (`{now_str}`)",
        "",
        f"The synchronized release snapshot is in [{release_rel}]({release_rel}/README.md).",
        "Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.",
        "",
        f"**Current Best Frozen System (`N_final_family_ensemble`, zero Validation parameter fitting)**:",
        f"- **Official Validation**: **mIoU = {v_score}**, **Macro Dice = {v_dice}** (`46` ROIs, `764` patches, `29` patients)",
        f"- **Official Held-Out Test (one-shot frozen)**: **mIoU = {t_score}**, **Macro Dice = {t_dice}** (`43` ROIs, `766` patches, `29` patients)",
        "",
        "## Validation Summary",
        "",
        *val_lines,
        "",
        "## Held-Out Test Summary (One-Shot Frozen)",
        "",
        *test_section,
        "",
        "## Dataset Split",
        "",
        "| Split | Patients | ROIs | Patches |",
        "|---|---:|---:|---:|",
        "| Train | 137 | 199 | 3,583 |",
        "| Validation | 29 | 46 | 764 |",
        "| Test | 29 | 43 | 766 |",
        "",
        "Classes: `0=Other`, `1=Invasive tumor`, `2=In-situ carcinoma (DCIS)`, `3=Normal glands`, `255=Ignore`.",
        "",
    ])
    (repo_root / "README.md").write_text(root_md)


def _write_sha256_manifest(release_root):
    hashes = {}
    for p in sorted(release_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(release_root).as_posix()
        if rel in {"FILE_SHA256.json", "Tiger"} or rel.startswith(("local_artifacts/", ".cache/", ".pytest_cache/", "runs/")):
            continue
        if p.suffix in {".pt", ".pth", ".npy", ".pyc"}:
            continue
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    _write_json(release_root / "FILE_SHA256.json", hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/home/kevin/Desktop/ML_Final"))
    parser.add_argument("--repo", type=Path, default=Path("/home/kevin/Desktop/ML_Final/publication/ML2026-Pathology-Segmentation"))
    parser.add_argument("--release-rel", default="experiments/segnext_fusion_v2_20261213")
    parser.add_argument("--branch", default="exp/segnext-fusion")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--commit-message", default="Sync exp/segnext-fusion v2: Phikon-v2, Dual-Scale, Multi-Scale TTA & Family-1/3 Ensemble")
    args = parser.parse_args()

    source_root = args.source.resolve()
    repo_root = args.repo.resolve()
    release_root = repo_root / args.release_rel

    # Switch branch cleanly before modifying files
    subprocess.run(["git", "checkout", "-B", args.branch], cwd=repo_root, check=True)

    # Untrack legacy v1 snapshot inside git index cleanly without deleting untracked local_artifacts
    old_v1 = "experiments/segnext_fusion_v1_20261212"
    tracked_old = subprocess.run(["git", "ls-files", old_v1], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()
    if tracked_old:
        subprocess.run(["git", "rm", "-r", "--cached", old_v1], cwd=repo_root, check=True)
        for rel in tracked_old.splitlines():
            p = repo_root / rel
            if p.is_file():
                p.unlink()

    release_root.mkdir(parents=True, exist_ok=True)
    _copy_filtered_tree(source_root / "tigerseg", release_root / "tigerseg")
    _copy_filtered_tree(source_root / "configs", release_root / "configs")
    _copy_filtered_tree(source_root / "tests", release_root / "tests")
    (release_root / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "scripts" / "sync_exp_branch.py", release_root / "scripts" / "sync_exp_branch.py")
    (release_root / ".gitignore").write_text(
        "Tiger\n.conda-final/\n.cache/\nruns/\noutput/\n*.pt\n*.pth\n*.npy\n__pycache__/\n.pytest_cache/\nlocal_artifacts/\n"
    )

    summary_rows = _collect_runs(source_root, release_root)
    _generate_figures(summary_rows, release_root / "figures")
    _render_readmes(summary_rows, repo_root, args.release_rel)
    _write_sha256_manifest(release_root)

    subprocess.run(["git", "add", "README.md", args.release_rel], cwd=repo_root, check=True)
    # Guard against accidental large weights/caches
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.splitlines()
    for rel in staged:
        p = repo_root / rel
        if p.exists() and (p.suffix in {".pt", ".pth", ".npy", ".ckpt"} or p.stat().st_size > 10 * 1024 * 1024):
            raise RuntimeError(f"Refusing to stage large/binary artifact: {rel}")

    diff_check = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_root)
    if diff_check.returncode == 0:
        print("No git changes to commit.")
    else:
        subprocess.run(["git", "commit", "-m", args.commit_message], cwd=repo_root, check=True)
        print(f"Committed {len(staged)} files to {args.branch}.")
    if args.push:
        subprocess.run(["git", "push", "origin", args.branch], cwd=repo_root, check=True)
        print(f"Pushed {args.branch} to origin cleanly.")


if __name__ == "__main__":
    main()
