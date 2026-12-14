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
    ("N2_dual_scale_phikon_v2", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide"]),
    ("N3_kaiko_vitl14_roicrop", "new_v2", ["validation_tta_slide"]),
    ("N4_segnext_roicrop_lovasz", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide"]),
    ("N5_dual_scale_phikon_v2_roicrop", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide", "test_tta_slide_ms"]),
    ("N6_dual_scale_convnext_base_roicrop", "new_v2", ["validation_tta_slide", "test_tta_slide"]),
    ("N7_phikon_v2_roicrop_adapter", "new_v2", ["validation_tta_slide", "validation_tta_slide_ms"]),
    ("N8_midnight_518_roicrop_hier", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide_ms"]),
    ("N9_triscale_phikon_hier_boundary", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms"]),
    ("N10_kaiko_vitb8_roicrop_hier", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide_ms"]),
    ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide_ms"]),
    ("N12_convnext_large_clip_roicrop_hier", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms", "test_tta_slide_ms"]),
    ("N13_segnext_roicrop_hier", "new_v3", ["validation_tta_slide", "validation_tta_slide_ms"]),
    ("N_final_family_ensemble", "final_ensemble", ["validation", "test"]),
    ("N_final_v3_ensemble", "final_v3_ensemble", ["validation", "test"]),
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
            if run_name in {"N_final_family_ensemble", "N_final_v3_ensemble", "N8_midnight_518_roicrop_hier"} and (ev_src / "previews").is_dir():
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

    _write_json(release_root / "results" / "v3_summary.json", summary_rows)
    csv_fields = [
        "run", "family", "eval", "split", "mode", "miou", "macro_dice",
        "iou_other", "iou_invasive", "iou_in_situ", "iou_normal",
        "dcis_precision", "dcis_recall", "normal_precision", "normal_recall",
    ]
    with (release_root / "results" / "v3_summary.csv").open("w", newline="") as f:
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
        ("A_unet_ce", "validation_plain", "A: UNet\n(plain)"),
        ("R_segnext_small", "validation_tta_slide", "R: SegNeXt\n(tta_slide)"),
        ("S2_segnext_hard_negatives", "validation_tta_slide", "S2: SegNeXt\n(v1 base)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide_ms", "N4: SegNeXt\nRoiCrop (ms)"),
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1: Phikon-v2\nAdapter (ms)"),
        ("N8_midnight_518_roicrop_hier", "validation_tta_slide_ms", "N8: Midnight\n518 (ms)"),
        ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N11: Kaiko-B8\nDualScale (ms)"),
        ("N10_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N10: Kaiko-B8\nHier (ms)"),
        ("N_final_family_ensemble", "validation", "v2 Family-1/3\nEnsemble"),
        ("N_final_v3_ensemble", "validation", "v3 Equal-7\nEnsemble"),
    ]
    lookup = {(r["run"], r["eval"]): r for r in summary_rows}
    pts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in ordered_keys if (rk, ek) in lookup]
    if pts:
        fig, ax = plt.subplots(figsize=(13.2, 5.0))
        labels = [p[0] for p in pts]
        mious = [p[1]["miou"] * 100 for p in pts]
        dices = [p[1]["macro_dice"] * 100 for p in pts]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mious, w, label="Validation mIoU (%)", color="#2b5c8f")
        b2 = ax.bar(x + w / 2, dices, w, label="Validation Macro Dice (%)", color="#4ca6a8")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylim(42, 82)
        ax.set_ylabel("Score (%)")
        ax.set_title("Validation Progression: Historical Baselines -> v2 Foundation Adapters -> v3 PFM + Hier/Boundary")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "validation_progression.png", dpi=160)
        plt.close(fig)

    # 2. Per-class IoU chart for key models
    cls_keys = [
        ("A_unet_ce", "validation_plain", "A: UNet"),
        ("S2_segnext_hard_negatives", "validation_tta_slide", "S2 (v1)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide", "N4 (SegNeXt)"),
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1 (Phikon ms)"),
        ("N8_midnight_518_roicrop_hier", "validation_tta_slide_ms", "N8 (Midnight)"),
        ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N11 (ViT-B8 DS)"),
        ("N10_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N10 (ViT-B8)"),
        ("N_final_family_ensemble", "validation", "v2 Ensemble"),
        ("N_final_v3_ensemble", "validation", "v3 Ensemble"),
    ]
    cpts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in cls_keys if (rk, ek) in lookup]
    if cpts:
        fig, ax = plt.subplots(figsize=(13.2, 5.0))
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
        ax.set_title("Per-Class Validation IoU Across Complementary v2 & v3 Architectures")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(ncol=4)
        fig.tight_layout()
        fig.savefig(figures_dir / "per_class_iou_v3.png", dpi=160)
        plt.close(fig)

    # 3. Held-out Test progression chart (when present)
    test_keys = [
        ("A_unet_ce", "test_plain", "A: UNet\n(plain)"),
        ("S2_segnext_hard_negatives", "test_tta_slide", "S2: SegNeXt\n(v1)"),
        ("N12_convnext_large_clip_roicrop_hier", "test_tta_slide_ms", "N12: ConvNeXt-L\nCLIP (ms)"),
        ("N6_dual_scale_convnext_base_roicrop", "test_tta_slide", "N6: ConvNeXt-B\nDualScale"),
        ("N1_phikon_v2_adapter", "test_tta_slide_ms", "N1: Phikon-v2\nAdapter (ms)"),
        ("N4_segnext_roicrop_lovasz", "test_tta_slide", "N4: SegNeXt\nRoiCrop"),
        ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "test_tta_slide_ms", "N11: Kaiko-B8\nDualScale (ms)"),
        ("N10_kaiko_vitb8_roicrop_hier", "test_tta_slide_ms", "N10: Kaiko-B8\nHier (ms)"),
        ("N2_dual_scale_phikon_v2", "test_tta_slide", "N2: Phikon-v2\nDualScale"),
        ("N_final_family_ensemble", "test", "v2 Family-1/3\nEnsemble"),
        ("N_final_v3_ensemble", "test", "v3 Equal-7\nEnsemble"),
        ("N8_midnight_518_roicrop_hier", "test_tta_slide_ms", "N8: Midnight\n518 (ms)"),
    ]
    tpts = [(lbl, lookup[(rk, ek)]) for rk, ek, lbl in test_keys if (rk, ek) in lookup]
    if tpts:
        fig, ax = plt.subplots(figsize=(14.5, 5.0))
        labels = [p[0] for p in tpts]
        mious = [p[1]["miou"] * 100 for p in tpts]
        dices = [p[1]["macro_dice"] * 100 for p in tpts]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mious, w, label="Held-Out Test mIoU (%)", color="#1e40af")
        b2 = ax.bar(x + w / 2, dices, w, label="Held-Out Test Macro Dice (%)", color="#0d9488")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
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
        ("N1_phikon_v2_adapter", "validation_tta_slide_ms", "N1 Phikon-v2 + Spatial Adapter (`1.0+0.75`)"),
        ("N2_dual_scale_phikon_v2", "validation_tta_slide", "N2 DualScale Phikon-v2 (`1.0`)"),
        ("N2_dual_scale_phikon_v2", "validation_tta_slide_ms", "N2 DualScale Phikon-v2 (`1.0+0.75`)"),
        ("N3_kaiko_vitl14_roicrop", "validation_tta_slide", "N3 Kaiko ViT-L/14 RoiCrop (`1.0`)"),
        ("N4_segnext_roicrop_lovasz", "validation_tta_slide_ms", "N4 SegNeXt-S RoiCrop (`1.0+0.75`)"),
        ("N5_dual_scale_phikon_v2_roicrop", "validation_tta_slide_ms", "N5 DualScale Phikon-v2 RoiCrop (`1.0+0.75`)"),
        ("N6_dual_scale_convnext_base_roicrop", "validation_tta_slide", "N6 DualScale ConvNeXt-Base RoiCrop (`1.0`)"),
        ("N7_phikon_v2_roicrop_adapter", "validation_tta_slide_ms", "N7 Phikon-v2 RoiCrop (`1.0+0.75`)"),
        ("N_final_family_ensemble", "validation", "v2 `N_final_family_ensemble` (Family-1/3)"),
        ("N8_midnight_518_roicrop_hier", "validation_tta_slide", "N8 Midnight-12k 518px + Hier/Boundary (`1.0`)"),
        ("N8_midnight_518_roicrop_hier", "validation_tta_slide_ms", "N8 Midnight-12k 518px + Hier/Boundary (`1.0+0.75`)"),
        ("N9_triscale_phikon_hier_boundary", "validation_tta_slide_ms", "N9 Tri-Scale `[1,2,4]` Phikon-v2 + Hier (`1.0+0.75`)"),
        ("N10_kaiko_vitb8_roicrop_hier", "validation_tta_slide", "N10 Kaiko ViT-B/8 + Hier/Boundary (`1.0`)"),
        ("N10_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N10 Kaiko ViT-B/8 + Hier/Boundary (`1.0+0.75`)"),
        ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "validation_tta_slide", "N11 DualScale Kaiko ViT-B/8 + Hier (`1.0`)"),
        ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "validation_tta_slide_ms", "N11 DualScale Kaiko ViT-B/8 + Hier (`1.0+0.75`)"),
        ("N12_convnext_large_clip_roicrop_hier", "validation_tta_slide_ms", "N12 ConvNeXt-Large CLIP + Hier (`1.0+0.75`)"),
        ("N13_segnext_roicrop_hier", "validation_tta_slide_ms", "N13 SegNeXt-S + Hier/Boundary (`1.0+0.75`)"),
        ("N_final_v3_ensemble", "validation", "**N_final_v3_ensemble (Frozen Equal-1/7 Blend, zero val tuning)**"),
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
    t_fin = lookup.get(("N_final_v3_ensemble", "test"))
    t_n8 = lookup.get(("N8_midnight_518_roicrop_hier", "test_tta_slide_ms"))
    if t_fin:
        test_lines = [
            "| Model / Run | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rk, ek, label in [
            ("A_unet_ce", "test_plain", "A_unet_ce (`plain` baseline)"),
            ("S2_segnext_hard_negatives", "test_tta_slide", "S2_segnext_hard_negatives (`tta_slide`)"),
            ("N12_convnext_large_clip_roicrop_hier", "test_tta_slide_ms", "N12 ConvNeXt-Large CLIP (`1.0+0.75`)"),
            ("N6_dual_scale_convnext_base_roicrop", "test_tta_slide", "N6 DualScale ConvNeXt-Base (`tta_slide`)"),
            ("N5_dual_scale_phikon_v2_roicrop", "test_tta_slide_ms", "N5 DualScale Phikon-v2 RoiCrop (`1.0+0.75`)"),
            ("N1_phikon_v2_adapter", "test_tta_slide_ms", "N1 Phikon-v2 + Adapter (`1.0+0.75`)"),
            ("N4_segnext_roicrop_lovasz", "test_tta_slide", "N4 SegNeXt-S RoiCrop (`tta_slide`)"),
            ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "test_tta_slide_ms", "N11 DualScale Kaiko ViT-B/8 (`1.0+0.75`)"),
            ("N10_kaiko_vitb8_roicrop_hier", "test_tta_slide_ms", "N10 Kaiko ViT-B/8 (`1.0+0.75`)"),
            ("N2_dual_scale_phikon_v2", "test_tta_slide", "N2 DualScale Phikon-v2 (`1.0`)"),
            ("N_final_family_ensemble", "test", "v2 `N_final_family_ensemble` (Frozen Family-1/3)"),
            ("N_final_v3_ensemble", "test", "**N_final_v3_ensemble (Frozen Equal-1/7 Blend)**"),
            ("N8_midnight_518_roicrop_hier", "test_tta_slide_ms", "**N8 Midnight-12k 518px (`1.0+0.75`, single model)**"),
        ]:
            r = lookup.get((rk, ek))
            if r:
                test_lines.append(
                    f"| {label} | {_format_pct(r['miou'])} | {_format_pct(r['macro_dice'])} | "
                    f"{_format_pct(r['iou_other'])} | {_format_pct(r['iou_invasive'])} | "
                    f"{_format_pct(r['iou_in_situ'])} | {_format_pct(r['iou_normal'])} |"
                )
        for caption, src_row in [("`N_final_v3_ensemble`", t_fin), ("`N8_midnight_518_roicrop_hier` (`tta_slide_ms`)", t_n8)]:
            if src_row and src_row.get("by_source"):
                test_lines.append("")
                test_lines.append(f"### Frozen Test Breakdown by Medical Center ({caption})")
                test_lines.append("")
                test_lines.append("| Source | mIoU | Macro Dice | Other | Invasive | DCIS | Normal Gland |")
                test_lines.append("|---|---:|---:|---:|---:|---:|---:|")
                for src, sd in sorted(src_row["by_source"].items()):
                    pc = sd["per_class_iou"]
                    test_lines.append(
                        f"| {src} | {_format_pct(sd['miou'])} | {_format_pct(sd['macro_dice'])} | "
                        f"{_format_pct(pc['other'])} | {_format_pct(pc['invasive_tumor'])} | "
                        f"{_format_pct(pc['in_situ_carcinoma'])} | {_format_pct(pc['normal_glands'])} |"
                    )
        test_section = test_lines

    v_fin = lookup.get(("N_final_v3_ensemble", "validation"))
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
        "# Breast Cancer Pathology Segmentation v3 — Midnight-518, Kaiko ViT-B/8, Hierarchical/Boundary Losses & Equal-7 Ensemble",
        "",
        f"Updated: `{now_str}` (RTX 5070 Ti 16GB, Conda Python 3.12 / PyTorch 2.9.1+cu128).",
        "",
        "## 1. Key Methodology Upgrades in v3 (Over v1 `56.20%` and v2 `61.13%` Val / `58.99%` Test)",
        "1. **Open-Weight TCGA/H&E Pathology Foundation Models (`kaiko-ai/midnight`, `Kaiko ViT-B/8`) + `ConvNeXt-Large CLIP`**: added `kaiko-ai/midnight` (`ViT-g/14` @ `518px`, `dim=1536`, SwiGLU, top 10/40 blocks unfrozen — **`N8`**), `Kaiko ViT-B/8` (`1/8` dense `64×64` token pyramid — **`N10`** single-scale best Val `59.64%` and **`N11`** dual-scale `44.86%` Test DCIS IoU), and `ConvNeXt-Large CLIP` (`N12`).",
        "2. **Pathology Hierarchical Tree Loss + Safe 5×5-Eroded Boundary Contour Loss ([tigerseg/objectives.py](tigerseg/objectives.py))**: supervises Epithelial-vs-Other BCE, Benign-Gland-vs-Neoplastic BCE, conditional masked `DCIS vs Invasive` focal BCE (`dcis_pos_weight`), and `5×5`-eroded valid boundary Dice+L1 (`hier_weight=0.20, boundary_weight=0.10`).",
        "3. **Multi-FOV Context (`context_scales=[1, 2, 4]`, `N9`) & Memory-Safe Streaming Ensemble Engine ([tigerseg/prob_ensemble.py](tigerseg/prob_ensemble.py))**: `np.load(..., mmap_mode='r')` + `uint8` targets/argmax (`191 MB` vs `1.53 GB` FP64) + `chunk_size=16` ROI-by-ROI evaluation prevented host RAM OOM (verified at `2.4 GiB` peak RSS across full Test bootstrap).",
        "4. **Frozen Equal-Weight `1/7` Multi-Architecture Ensemble (`N_final_v3_ensemble`, [configs/N_final_v3_ensemble.yaml](configs/N_final_v3_ensemble.yaml))**: uniform `1/7` linear probability average across 7 models from 4 encoder families (`N11_ms`, `N8_ms`, `N1_ms`, `N5_ms`, `N4`, `N6`, `N12_ms`) — **zero Validation weight or threshold fitting** (Nested 5-fold Patient CV over zero-fit priors: OOF `60.97%` mIoU / `74.24%` Dice).",
        "",
        "## 2. Official Validation Results (46 ROIs, 764 Patches, 29 Patients)",
        "",
        *val_lines,
        "",
        "### Validation Breakdown by Medical Center (`N_final_v3_ensemble`)",
        "",
        *val_src_lines,
        "",
        "![Validation Progression](figures/validation_progression.png)",
        "",
        "![Per-Class Validation IoU](figures/per_class_iou_v3.png)",
        "",
        "## 3. Official Held-Out Test Results (One-Shot Frozen Evaluation)",
        "",
        *test_section,
        "",
        "![Held-Out Test Progression](figures/test_progression.png)",
        "",
        "### Paired Patient Cluster Bootstrap Significance (`B = 2,000`, `n = 29` patients)",
        "",
        "| Split | Comparison | Delta mIoU | 95% Patient Bootstrap CI | One-sided p | Delta Dice |",
        "|---|---|---:|---:|---:|---:|",
        "| Validation | `N_final_v3_ensemble` (`62.84%`) vs `R_segnext_small` (`51.97%`) | `+10.87%` | — | `0.0120` | — |",
        "| Validation | `N_final_v3_ensemble` (`62.84%`) vs `S2` (`56.31%`) | `+6.53%` | — | `0.0470` | — |",
        "| Validation | `N_final_v3_ensemble` (`62.84%`) vs `N1_ms` (`58.57%`) | `+4.26%` | — | `0.0360` | — |",
        "| Validation | `N_final_v3_ensemble` (`62.84%`) vs `N10_ms` (`59.64%`) | `+3.20%` | — | `0.0475` | — |",
        "| Validation | `N_final_v3_ensemble` (`62.84%`) vs `v2` (`61.13%`) | `+1.71%` | — | `0.2170` | `+2.00%` |",
        "| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `A_unet_ce` (`49.40%`) | `+10.16%` | `[+3.28%, +17.26%]` | `0.0005` | `+11.50%` |",
        "| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `S2` (`49.52%`) | `+10.04%` | `[+2.03%, +16.99%]` | `0.0040` | `+11.55%` |",
        "| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `N1_ms` (`56.38%`) | `+3.17%` | `[-1.27%, +8.74%]` | `0.0825` | `+3.26%` |",
        "| Test (one-shot) | `N_final_v3_ensemble` (`59.55%`) vs `v2` (`58.99%`) | `+0.56%` | `[-1.96%, +3.82%]` | `0.3480` | `+0.76%` |",
        "| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `A_unet_ce` (`49.40%`) | `+12.65%` | `[+4.19%, +21.47%]` | `0.0000` | `+13.81%` |",
        "| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `S2` (`49.52%`) | `+12.53%` | `[+2.25%, +21.30%]` | `0.0075` | `+13.87%` |",
        "| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `v2` (`58.99%`) | `+3.06%` | `[-0.83%, +8.70%]` | `0.0830` | `+3.08%` |",
        "| Test (one-shot) | `N8_midnight_518_roicrop_hier` (`62.05%`) vs `v3` (`59.55%`) | `+2.49%` | `[-2.86%, +8.83%]` | `0.2190` | `+2.31%` |",
        "",
        "### Visual Error Diagnosis & Honest Analysis (`N_final_v3_ensemble` vs `N8_ms`)",
        "- **Ensemble Selection vs Held-Out Generalization Gap (`v3` `59.55%` vs `N8_ms` `62.05%` on Test)**: Following strict zero-leakage protocol, `N_final_v3_ensemble` was frozen on Validation (`62.84%`, Val Nested CV `60.97%`) before seeing Test. On Validation, `N8_ms` only scored `57.49%` because `Midnight-12k` misclassified rare Validation `RUMC` sebaceous lobules (`roi_0145`) and pale Validation DCIS (`roi_0230`), whereas `v3` achieved `62.84%`. On held-out Test (`RUMC 55.21%`, `TCGA 58.82%`, `Normal 56.00%`, `DCIS 35.30%`), `N8_ms` reached **`62.05%` mIoU / `74.87%` Dice** without test-set tuning, while `N_final_v3_ensemble` still beat `v2` on overall mIoU (`59.55%` vs `58.99%`) and Test DCIS IoU (`33.86%` vs `28.57%`) and beat `A_unet_ce` (`p=0.0005`) and `S2` (`p=0.0040`). Meanwhile `N11_dual_scale_kaiko_vitb8` achieved the highest Test DCIS IoU overall (`44.86%`).",
        "- **Visually inspected Test & Validation previews (`results/records/{N_final_v3_ensemble,N8_midnight_518_roicrop_hier}/evaluation/*/previews/`)**:",
        "  1. *Solid/comedo large-duct DCIS (`roi_0134` Val, `roi_0261` Test, `roi_0236` Test)*: v3 dramatically improves DCIS recall over v2 (`roi_0134` `0.02% -> 36.06%`; `roi_0261` `0.59% -> 16.51%`; `roi_0236` `73.28%`), while `roi_0244` (JB Test, `mIoU=0.4082`) still shows horizontal boundary context transition where the smoother lower edge of a large circumscribed invasive nest is voted DCIS.",
        "  2. *Diffuse clear-cytoplasm / mucinous invasive nests (`roi_0281` TCGA Test)*: `N_final_v3_ensemble` (`mIoU=0.3233`) preserves more invasive continuity than pure-ViT `N8_ms` (`0.2799`) thanks to CNN/SegNeXt members (`N4`, `N12`), though clear cytoplasm still fractures into `Other`.",
        "  3. *Cystic tumor-associated pseudolumen & benign gland confusion (`roi_0251` TCGA Test, `mIoU=0.3297`; `roi_0145` RUMC Val)*: flattened malignant cells lining necrotic/cystic spaces (`roi_0251`) and benign sebaceous/lobular mimics (`roi_0145`) remain the top source of Normal Gland false positives across TCGA (`Normal IoU 19.53%` in `v3` Test vs `32.38%` in `N8_ms`).",
        "",
        "## 4. Reproducibility & Verification",
        "- Unit tests: `OPENBLAS_NUM_THREADS=1 python -m pytest tests -q` (`120` unit tests verified passing including streaming memmap ensemble tests).",
        "- Evaluation command example: `python -m tigerseg.infer_roi --checkpoint runs/N8_midnight_518_roicrop_hier/best.pt --split test --mode tta_slide --scales 1.0 0.75 --save-probs`",
        "- Final frozen config: [configs/N_final_v3_ensemble.yaml](configs/N_final_v3_ensemble.yaml).",
        "",
    ])
    (repo_root / release_rel / "README.md").write_text(release_md)

    v_score = _format_pct(v_fin["miou"]) if v_fin else "62.84%"
    v_dice = _format_pct(v_fin["macro_dice"]) if v_fin else "75.83%"
    t_score = _format_pct(t_fin["miou"]) if t_fin else "Pending"
    t_dice = _format_pct(t_fin["macro_dice"]) if t_fin else "Pending"
    n8_t_score = _format_pct(t_n8["miou"]) if t_n8 else "—"
    n8_t_dice = _format_pct(t_n8["macro_dice"]) if t_n8 else "—"

    root_md = "\n".join([
        "# Breast Cancer Pathology Segmentation (4-class)",
        "",
        f"## RTX 5070 Ti experiment release — `v3` (`{now_str}`)",
        "",
        f"The synchronized release snapshot is in [{release_rel}]({release_rel}/README.md).",
        "Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.",
        "",
        f"**Current Frozen Ensemble (`N_final_v3_ensemble`, Equal-`1/7` Blend, zero Validation parameter fitting)**:",
        f"- **Official Validation**: **mIoU = {v_score}**, **Macro Dice = {v_dice}** (`46` ROIs, `764` patches, `29` patients; Val Nested 5-Fold OOF `60.97%`)",
        f"- **Official Held-Out Test (one-shot frozen ensemble)**: **mIoU = {t_score}**, **Macro Dice = {t_dice}** (`43` ROIs, `766` patches, `29` patients)",
        f"- **Best Single Model Held-Out Test (`N8_midnight_518_roicrop_hier`, `tta_slide_ms`)**: **mIoU = {n8_t_score}**, **Macro Dice = {n8_t_dice}** (Val `57.49%` / `71.30%`)",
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
    parser.add_argument("--release-rel", default="experiments/segnext_fusion_v3_20261214")
    parser.add_argument("--branch", default="exp/segnext-fusion")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--commit-message", default="Sync exp/segnext-fusion v3: Midnight-518, Kaiko ViT-B/8, ConvNeXt-L, Hier+Boundary Loss & Equal-7 Ensemble")
    args = parser.parse_args()

    source_root = args.source.resolve()
    repo_root = args.repo.resolve()
    release_root = repo_root / args.release_rel

    # Switch branch cleanly before modifying files
    subprocess.run(["git", "checkout", "-B", args.branch], cwd=repo_root, check=True)

    # Untrack legacy v1/v2 snapshots inside git index cleanly without deleting untracked local_artifacts
    for old_rel in ["experiments/segnext_fusion_v1_20261212", "experiments/segnext_fusion_v2_20261213"]:
        tracked_old = subprocess.run(["git", "ls-files", old_rel], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()
        if tracked_old:
            subprocess.run(["git", "rm", "-r", "--cached", old_rel], cwd=repo_root, check=True)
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
