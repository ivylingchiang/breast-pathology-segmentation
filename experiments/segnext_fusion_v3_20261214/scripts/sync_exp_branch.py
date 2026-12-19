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
    ("N10_ablation_no_hier", "ablation_k4", ["validation_tta_slide", "validation_tta_slide_ms"]),
    ("N10_ablation_dcis_only_hier", "ablation_k4", ["validation_tta_slide", "validation_tta_slide_ms"]),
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
        "confusion_matrix": data.get("confusion_matrix"),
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


def _generate_figures(summary_rows, figures_dir, records_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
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

    # 4. Cross-branch comparison chart (from branch READMEs & results-w4 compare_branches.txt)
    v3_val = lookup.get(("N_final_v3_ensemble", "validation"))
    v3_tst = lookup.get(("N_final_v3_ensemble", "test"))
    n8_val = lookup.get(("N8_midnight_518_roicrop_hier", "validation_tta_slide_ms"))
    n8_tst = lookup.get(("N8_midnight_518_roicrop_hier", "test_tta_slide_ms"))
    if v3_val and v3_tst and n8_tst:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
        br_labels = [
            "main Control\n(B3 3-seed)", "b1-experiments\n(uc2 3-seed)", "b2-experiments\n(b2_m13 best)",
            "exp/b3\n(b3_m2_m3)", "exp/b3-mods-v2\n(m1m3 best)", "results-w4\n(ens_w4)",
            "exp/segnext-fusion\n(v3 Equal-7)", "exp/segnext-fusion\n(N8 Midnight single)",
        ]
        val_vals = [46.40, 47.30, 48.10, 50.47, 51.40, 62.54, v3_val["miou"] * 100, n8_val["miou"] * 100 if n8_val else 57.49]
        tst_vals = [48.60, np.nan, np.nan, np.nan, np.nan, 56.49, v3_tst["miou"] * 100, n8_tst["miou"] * 100]
        xb = np.arange(len(br_labels))
        wb = 0.36
        bv = ax1.bar(xb - wb / 2, val_vals, wb, label="Validation mIoU (%)", color="#3b82f6")
        bt = ax1.bar(xb + wb / 2, np.nan_to_num(tst_vals, nan=0.0), wb, label="Held-Out Test mIoU (%)", color="#0f766e")
        for bar, tv in zip(bt, tst_vals):
            if np.isnan(tv):
                bar.set_visible(False)
        for bar in bv:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        for bar, tv in zip(bt, tst_vals):
            if not np.isnan(tv):
                ax1.text(bar.get_x() + bar.get_width() / 2, tv + 0.4, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax1.set_xticks(xb)
        ax1.set_xticklabels(br_labels, fontsize=7.4, rotation=15, ha="right")
        ax1.set_ylim(40, 69)
        ax1.set_ylabel("mIoU (%)")
        ax1.set_title("Cross-Branch Repository Comparison (mIoU %)")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax1.legend(loc="upper left", fontsize=8.5)

        cats = ["Test mIoU", "Invasive IoU", "DCIS IoU", "Normal IoU", "TCGA DCIS"]
        ens_w4_t = [56.49, 69.66, 27.06, 46.15, 33.60]
        v3_t_arr = [
            v3_tst["miou"] * 100, v3_tst["iou_invasive"] * 100, v3_tst["iou_in_situ"] * 100,
            v3_tst["iou_normal"] * 100, v3_tst["by_source"]["TCGA"]["per_class_iou"]["in_situ_carcinoma"] * 100,
        ]
        n8_t_arr = [
            n8_tst["miou"] * 100, n8_tst["iou_invasive"] * 100, n8_tst["iou_in_situ"] * 100,
            n8_tst["iou_normal"] * 100, n8_tst["by_source"]["TCGA"]["per_class_iou"]["in_situ_carcinoma"] * 100,
        ]
        xc = np.arange(len(cats))
        wc = 0.25
        for idx, (arr, lbl, clr) in enumerate([
            (ens_w4_t, "results-w4 ens_w4", "#94a3b8"),
            (v3_t_arr, "v3 Equal-7 (frozen)", "#2563eb"),
            (n8_t_arr, "N8 Midnight-518 (single)", "#059669"),
        ]):
            bars = ax2.bar(xc + (idx - 1) * wc, arr, wc, label=lbl, color=clr)
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax2.set_xticks(xc)
        ax2.set_xticklabels(cats, fontsize=8.5)
        ax2.set_ylim(0, 82)
        ax2.set_ylabel("Held-Out Test Score (%)")
        ax2.set_title("Test Head-to-Head: ens_w4 vs v3 Equal-7 vs N8 Midnight")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.2)
        fig.tight_layout()
        fig.savefig(figures_dir / "branch_comparison.png", dpi=160)
        plt.close(fig)

    # 5. Confusion matrix + Medical-center breakdown (v3 Test & Val + N8 Test)
    if v3_tst and v3_tst.get("confusion_matrix") and v3_val and n8_tst:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.0, 1.15]})
        cm = np.asarray(v3_tst["confusion_matrix"], dtype=np.float64)
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        im = ax1.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        cls_names = ["Other", "Invasive", "DCIS", "Normal"]
        ax1.set_xticks(range(4))
        ax1.set_yticks(range(4))
        ax1.set_xticklabels(cls_names, fontsize=9)
        ax1.set_yticklabels(cls_names, fontsize=9)
        ax1.set_xlabel("Predicted Class")
        ax1.set_ylabel("Ground Truth Class")
        ax1.set_title("N_final_v3_ensemble Held-Out Test Confusion Matrix (Row %)")
        for i in range(4):
            for j in range(4):
                v = row_pct[i, j]
                ax1.text(j, i, f"{v:.1f}%", ha="center", va="center",
                         color="white" if v > 50 else "#0f172a", fontsize=9.5, fontweight="bold")

        centers = ["TCGA", "RUMC", "JB"]
        xsrc = np.arange(len(centers))
        wsrc = 0.25
        for idx, (row_obj, lbl, clr) in enumerate([
            (v3_val, "v3 Validation", "#3b82f6"),
            (v3_tst, "v3 Test (Frozen)", "#1d4ed8"),
            (n8_tst, "N8 Midnight Test", "#059669"),
        ]):
            vals = [row_obj["by_source"][c]["miou"] * 100 for c in centers]
            bars = ax2.bar(xsrc + (idx - 1) * wsrc, vals, wsrc, label=lbl, color=clr)
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax2.set_xticks(xsrc)
        ax2.set_xticklabels(["TCGA\n(Dark Stain)", "RUMC\n(Pale Benign/DCIS)", "JB\n(Pale Benign)"], fontsize=9)
        ax2.set_ylim(35, 72)
        ax2.set_ylabel("Center mIoU (%)")
        ax2.set_title("Cross-Hospital Domain Generalization (mIoU %)")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(figures_dir / "confusion_and_sources.png", dpi=160)
        plt.close(fig)

    # 6. Training dynamics from real history.csv + parameter efficiency
    if records_dir is not None:
        curves = [
            ("N8_midnight_518_roicrop_hier", "N8 Midnight-518 (ViT-g/14)", "#059669"),
            ("N10_kaiko_vitb8_roicrop_hier", "N10 Kaiko ViT-B/8", "#2563eb"),
            ("N11_dual_scale_kaiko_vitb8_roicrop_hier", "N11 DualScale ViT-B/8", "#7c3aed"),
            ("N1_phikon_v2_adapter", "N1 Phikon-v2 + Adapter", "#d97706"),
            ("N4_segnext_roicrop_lovasz", "N4 SegNeXt-S (ImageNet)", "#dc2626"),
        ]
        loaded = []
        for rname, lbl, clr in curves:
            hf = records_dir / rname / "history.csv"
            if hf.is_file():
                with hf.open() as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    col = "validation_miou" if "validation_miou" in rows[0] else "miou"
                    ep = [int(r["epoch"]) for r in rows]
                    vm = [float(r[col]) * 100 for r in rows]
                    mem = max(float(r.get("peak_gpu_gib", 0) or 0) for r in rows)
                    loaded.append((lbl, clr, ep, vm, mem))
        if loaded:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
            for lbl, clr, ep, vm, _ in loaded:
                ax1.plot(ep, vm, marker="o", linewidth=2.0, markersize=4.5, label=lbl, color=clr)
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Patch Validation mIoU (%)")
            ax1.set_title("Training Convergence Speed: Pathology FMs vs ImageNet CNN")
            ax1.set_ylim(34, 60)
            ax1.grid(linestyle="--", alpha=0.4)
            ax1.legend(fontsize=8.2)

            m_names = ["N8\nMidnight", "N10\nViT-B/8", "N11\nDS B/8", "N1\nPhikon", "N5\nDS Phikon", "N12\nConvNeXt-L", "N6\nConvNeXt-B", "N4\nSegNeXt-S"]
            tot_p = [1146.7, 94.7, 96.3, 313.1, 314.9, 208.2, 100.5, 13.9]
            trn_p = [293.6, 94.7, 96.3, 313.1, 263.5, 208.2, 100.5, 13.9]
            xm = np.arange(len(m_names))
            wm = 0.36
            b_tot = ax2.bar(xm - wm / 2, tot_p, wm, label="Total Params (M)", color="#64748b")
            b_trn = ax2.bar(xm + wm / 2, trn_p, wm, label="Trainable Params (M)", color="#0ea5e9")
            ax2.text(b_tot[0].get_x() + b_tot[0].get_width() / 2, tot_p[0] + 15, "1147M", ha="center", va="bottom", fontsize=7.0, color="#475569")
            for b in b_trn:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2, h + 15, f"{h:.0f}M", ha="center", va="bottom", fontsize=7.0)
            ax2.set_xticks(xm)
            ax2.set_xticklabels(m_names, fontsize=7.5)
            ax2.set_ylabel("Parameters (Millions)")
            ax2.set_title("Model Footprint on 16 GiB GPU (Freeze + bf16 + GC)", fontsize=10.5)
            ax2.set_ylim(0, 1320)
            ax2.grid(axis="y", linestyle="--", alpha=0.4)
            ax2.legend(fontsize=8.5)
            fig.tight_layout()
            fig.savefig(figures_dir / "training_dynamics.png", dpi=160)
            plt.close(fig)

    # 7. Visual Architecture Overview Diagram for N10 + N_final_v3_ensemble
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="#eff6ff", ec="#2563eb", fs=8.3, fw="normal"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.18",
                           facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color="#0f172a")

    def arrow(ax, x1, y1, x2, y2, clr="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", color=clr, lw=1.4))

    axL.set_title("A. Best Single Val Model: N10_kaiko_vitb8_roicrop_hier (94.7M, Val 59.64%)", fontsize=10.5, fontweight="bold", pad=8)
    box(axL, 2.2, 8.8, 5.6, 0.85, "Input RGB Patch (B, 3, 512, 512)\nRoiCrop [0.9..1.15] + Wide H&E Stain [0.65..1.40]", fc="#f8fafc", ec="#475569", fs=8.0, fw="bold")
    box(axL, 0.4, 6.2, 4.6, 1.85, "Kaiko ViT-B/8 Backbone\n(12 blocks, dim=768, patch=8)\nDense 64x64 Tokens (1/8 Grid)\nLayers [2, 5, 8, 11] Extracted", fc="#eff6ff", ec="#2563eb", fs=8.0)
    box(axL, 5.5, 6.3, 4.1, 1.65, "SpatialDetailBranch (CNN)\n3x3 Conv s=2 -> 1/4 (64ch) & 1/8 (128ch)\n1x1 Proj (256ch) * gamma4, gamma8", fc="#fef3c7", ec="#d97706", fs=7.8)
    box(axL, 0.4, 3.8, 9.2, 1.65, "ViTDet 1/8 Pyramid (_ViTPyramidHead, 256ch)\nL2: ConvTranspose 2x -> 1/4 (+ gamma4*CNN)  |  L5: 1/8 (+ gamma8*CNN)\nL8: MaxPool 2x -> 1/16  |  L11: MaxPool 4x -> 1/32", fc="#ecfdf5", ec="#059669", fs=8.0)
    box(axL, 1.8, 2.0, 6.4, 1.15, "UPerNetDecoder (PPM + FPN, 256ch)\n+ SegHead (4x Bilinear) -> Logits (B, 4, 512, 512)", fc="#eef2ff", ec="#4f46e5", fs=8.2, fw="bold")
    box(axL, 0.6, 0.3, 8.8, 1.1, "Composite Pathology Loss: CE+Dice+Lovasz + 3-Level Clinical Hierarchy\n(Epi/Stroma -> Benign/Tumor -> Masked DCIS/Invasive Focal BCE) + 5x5 Boundary Dice+L1", fc="#fff1f2", ec="#e11d48", fs=7.6)
    arrow(axL, 3.5, 8.8, 2.7, 8.08)
    arrow(axL, 6.5, 8.8, 7.5, 7.98)
    arrow(axL, 2.7, 6.2, 2.7, 5.48)
    arrow(axL, 7.5, 6.3, 6.5, 5.48)
    arrow(axL, 5.0, 3.8, 5.0, 3.18)
    arrow(axL, 5.0, 2.0, 5.0, 1.43)

    axR.set_title("B. Frozen Ensemble: N_final_v3_ensemble (4 Families, 7 Models = 2.19B)", fontsize=10.5, fontweight="bold", pad=8)
    box(axR, 2.0, 8.85, 6.0, 0.8, "Full Pathology ROI (H x W x 3)\nGaussian Stride-256 Sliding Window + D4 8x TTA", fc="#f8fafc", ec="#475569", fs=8.0, fw="bold")
    box(axR, 0.3, 6.2, 4.5, 2.0, "Family 1: High-Res / Giant ViT\n(Hier + 5x5 Boundary Loss)\n• N11: DualScale ViT-B/8 (96.3M)\n• N8: Midnight-12k 518px (1147M/294M)", fc="#eff6ff", ec="#2563eb", fs=7.6)
    box(axR, 5.2, 6.2, 4.5, 2.0, "Family 2: Phikon-v2 ViT-L/16\n(Spatial Adapter + DualScale)\n• N1: Phikon-v2 Adapter (313.1M)\n• N5: DualScale Phikon RoiCrop (314.9M)", fc="#f5f3ff", ec="#7c3aed", fs=7.6)
    box(axR, 0.3, 3.7, 4.5, 1.9, "Family 3: Multi-Scale Strip CNN\n(Matrix Decomposition Head)\n• N4: SegNeXt MSCAN-S (13.9M)\n  + LightHamHead (NMF2D)", fc="#ecfdf5", ec="#059669", fs=7.6)
    box(axR, 5.2, 3.7, 4.5, 1.9, "Family 4: Large-Kernel CNN\n(Local Continuity + CLIP)\n• N6: DualScale ConvNeXt-B (100.5M)\n• N12: ConvNeXt-L CLIP (208.2M)", fc="#fef3c7", ec="#d97706", fs=7.6)
    box(axR, 1.0, 1.8, 8.0, 1.25, "Equal-Weight Late Probability Blend (1/7 * sum P_i)\nZero Validation Weight/Bias Fitting | Scales: [1.0, 0.75] (5) & [1.0] (2)", fc="#eef2ff", ec="#4f46e5", fs=8.1, fw="bold")
    box(axR, 0.8, 0.3, 8.4, 1.0, "Validation: 62.84% mIoU / 75.83% Dice (OOF CV 60.97%)\nHeld-Out Test: 59.55% mIoU / 72.56% Dice  (DCIS 33.86% | N8 Single: 62.05%)", fc="#ecfeff", ec="#0891b2", fs=7.9, fw="bold")
    arrow(axR, 3.5, 8.85, 2.5, 8.23)
    arrow(axR, 6.5, 8.85, 7.5, 8.23)
    arrow(axR, 2.5, 6.2, 2.5, 5.63)
    arrow(axR, 7.5, 6.2, 7.5, 5.63)
    arrow(axR, 2.5, 3.7, 3.6, 3.08)
    arrow(axR, 7.5, 3.7, 6.4, 3.08)
    arrow(axR, 5.0, 1.8, 5.0, 1.33)

    fig.tight_layout()
    fig.savefig(figures_dir / "architecture_overview.png", dpi=160)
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
        "",
        "## 1.5 Architecture Diagrams & Ensemble Composition",
        "",
        f"![Model Architecture Overview](figures/architecture_overview.png)",
        "",
        "### `N10_kaiko_vitb8_roicrop_hier` (Best Single Val Model: `59.64%` mIoU, `94.7M` Params)",
        "- **High-Density `1/8` Token Grid**: `Kaiko ViT-B/8` (`patch=8`, `dim=768`, `12` blocks) produces `64×64 = 4,096` spatial tokens at `512×512` (4× denser than `ViT-L/16`). Multi-layer `[2, 5, 8, 11]` features build the `[1/4, 1/8, 1/16, 1/32]` `_ViTPyramidHead` (`256ch`).",
        "- **Parallel CNN Spatial Adapter (`SpatialDetailBranch`)**: Extracts crisp `1/4` (`64ch -> 256ch`) and `1/8` (`128ch -> 256ch`) CNN features directly from RGB and fuses them into ViT pyramid levels `0` and `1` via learnable channel gates `gamma4`, `gamma8` (`init=0.2`), then decodes via `UPerNetDecoder` (`256ch`).",
        "",
        "### `N_final_v3_ensemble` (4 Architectural Families, 7 Models = `2,193.6M` Total Params, Equal `1/7` Blend)",
        "",
        "| Family | Member | Architecture & Pretraining | Params (Total / Trainable) | Loss / Context | Inference (`stride=256`) |",
        "|---|---|---|---:|---|---|",
        "| 1. High-Res / Giant ViT | `N11` ([YAML](configs/N11_dual_scale_kaiko_vitb8_roicrop_hier.yaml)) | Dual-Scale `Kaiko ViT-B/8` + `SpatialDetailBranch` + `UPerNet` | `96.3M / 96.3M` | `context_scale=2`, Hier `0.15` + Bnd `0.10` | `tta_slide (1.0 + 0.75)` |",
        "| 1. High-Res / Giant ViT | `N8` ([YAML](configs/N8_midnight_518_roicrop_hier.yaml)) | `kaiko-ai/midnight` `ViT-g/14` (freeze 30/40) + Adapter + `UPerNet` | `1,146.7M / 293.6M` | `RoiCrop`, Hier `0.20` + Bnd `0.15` | `tta_slide (1.0 + 0.75)` |",
        "| 2. `Phikon-v2` ViT-L/16 | `N1` ([YAML](configs/N1_phikon_v2_adapter.yaml)) | `owkin/phikon-v2` + `SpatialDetailBranch` + `UPerNet` | `313.1M / 313.1M` | `ce_dice_lovasz`, `stain_augment` | `tta_slide (1.0 + 0.75)` |",
        "| 2. `Phikon-v2` ViT-L/16 | `N5` ([YAML](configs/N5_dual_scale_phikon_v2_roicrop.yaml)) | Dual-Scale `owkin/phikon-v2` (freeze 4/24) + Adapter + `UPerNet` | `314.9M / 263.5M` | `context_scale=2`, `RoiCrop`, Wide H&E | `tta_slide (1.0 + 0.75)` |",
        "| 3. Strip-Attention CNN | `N4` ([YAML](configs/N4_segnext_roicrop_lovasz.yaml)) | OpenMMLab `MSCAN-S` + `LightHamHead` (`NMF2D` rank-16) | `13.9M / 13.9M` | `RoiCrop`, `ce_dice_lovasz` | `tta_slide (1.0)` |",
        "| 4. Large-Kernel CNN | `N6` ([YAML](configs/N6_dual_scale_convnext_base_roicrop.yaml)) | Dual-Scale `ConvNeXt-Base` (`IN-22k`) + `UPerNet` | `100.5M / 100.5M` | `context_scale=2`, `RoiCrop` | `tta_slide (1.0)` |",
        "| 4. Large-Kernel CNN | `N12` ([YAML](configs/N12_convnext_large_clip_roicrop_hier.yaml)) | `ConvNeXt-Large CLIP` (`LAION-2B+IN12k`) + `UPerNet` | `208.2M / 208.2M` | `RoiCrop [0.85..1.35]`, Hier `0.20` + Bnd `0.15` | `tta_slide (1.0 + 0.75)` |",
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
        "![Training Convergence & Model Footprint](figures/training_dynamics.png)",
        "",
        "## 3. Official Held-Out Test Results & Cross-Branch Comparison",
        "",
        *test_section,
        "",
        "![Held-Out Test Progression](figures/test_progression.png)",
        "",
        "![Cross-Branch Repository Comparison](figures/branch_comparison.png)",
        "",
        "![Confusion Matrix & Hospital Domain Breakdown](figures/confusion_and_sources.png)",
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

    fig_prefix = f"{release_rel}/figures"
    prev_val_prefix = f"{release_rel}/results/records/N_final_v3_ensemble/evaluation/validation/previews"
    prev_tst_prefix = f"{release_rel}/results/records/N_final_v3_ensemble/evaluation/test/previews"
    cfg_prefix = f"{release_rel}/configs"

    root_md = "\n".join([
        "# Breast Cancer Pathology Segmentation (4-class)",
        "",
        f"## RTX 5070 Ti experiment release — `v3` (`{now_str}`)",
        "",
        f"Full release snapshot & tables: [{release_rel}/README.md]({release_rel}/README.md).",
        "Dataset images (`Tiger/`), probability caches (`*.npy`), and large checkpoints (`*.pt`) stay local outside Git.",
        "",
        f"**Current Frozen Ensemble (`N_final_v3_ensemble`, Equal-`1/7` Blend, zero Validation parameter fitting)**:",
        f"- **Official Validation**: **mIoU = {v_score}**, **Macro Dice = {v_dice}** (`46` ROIs, `764` patches, `29` patients; Val Nested 5-Fold OOF `60.97%`)",
        f"- **Official Held-Out Test (frozen ensemble)**: **mIoU = {t_score}**, **Macro Dice = {t_dice}** (`43` ROIs, `766` patches, `29` patients; **DCIS IoU `33.86%`**)",
        f"- **Best Single Model Validation (`N10_kaiko_vitb8_roicrop_hier`, `tta_slide_ms`)**: **mIoU = 59.64%**, **Macro Dice = 73.50%** (Test `59.48%` / `72.87%`)",
        f"- **Best Single Model Held-Out Test (`N8_midnight_518_roicrop_hier`, `tta_slide_ms`)**: **mIoU = {n8_t_score}**, **Macro Dice = {n8_t_dice}** (Val `57.49%` / `71.30%`; **TCGA Test DCIS `46.68%`**)",
        "",
        "---",
        "",
        "## Cross-Branch Comparison (All Group K Branches on GitHub)",
        "",
        "Standardized pixel-level & per-source metrics cross-verified against `origin/results-w4` (`results/branches/compare_branches.txt`, Validation `144,239,542` px & Test `144,221,316` px):",
        "",
        "| Branch | Method / Best Entry | Val mIoU | Test mIoU | Test DCIS | Test Normal | TCGA Test DCIS |",
        "|---|---|---:|---:|---:|---:|---:|",
        "| `exp/segnext-fusion` (**v3 Ensemble**) | 4-family 7-model equal blend (`N_final_v3_ensemble`) | **62.84%** | **59.55%** | **33.86%** | 46.61% | **41.50%** |",
        "| `exp/segnext-fusion` (**N8 single**) | `Midnight-12k ViT-g/14 @ 518px` + Adapter + Hier/Bnd Loss | 57.49% | **62.05%** | **35.30%** | **56.00%** | **46.68%** |",
        "| `results-w4` (`ens_w4`) | `UNI2-h` + `H-optimus-0` 2-model blend (`tta`) | 62.54% | 56.49% | 27.06% | 46.15% | 33.60% |",
        "| `exp/b3-mods-v2` | `SegFormer MiT-B2` + sampling + HED (3-seed mean) | 51.40% | — | — | — | — |",
        "| `exp/b3` | `SegFormer MiT-B2` + CE+Dice+HED (seed 42) | 50.47% | — | — | — | — |",
        "| `b2-experiments` | `DeepLabV3+ R34` + sampling + HED (`b2_m13_samp_hed`) | 48.10% | — | — | — | — |",
        "| `b1-experiments` | `U-Net R34` (`uc2` 3-seed best / `ud4` seed 42) | 47.30% | — | — | — | — |",
        "| `main` (GPU Control) | `SegFormer MiT-B2` B3 recipe (`t1_sf2_r0`, 3 seeds) | 46.40% | 48.60% | 14.60% | 23.30% | — |",
        "",
        f"![Cross-Branch Repository Comparison]({fig_prefix}/branch_comparison.png)",
        "",
        "---",
        "",
        "## Model Architectures (`N_final_v3_ensemble` & `N10_kaiko_vitb8_roicrop_hier`)",
        "",
        f"![Model Architecture Overview]({fig_prefix}/architecture_overview.png)",
        "",
        "### 1. `N10_kaiko_vitb8_roicrop_hier` (Best Single Val Model — `94.7M` params, Val `59.64%`)",
        f"- **Encoder**: `Kaiko ViT-B/8` ([YAML]({cfg_prefix}/N10_kaiko_vitb8_roicrop_hier.yaml), `timm` `patch_size=8`, `dim=768`, `depth=12`) yields `64×64 = 4,096` tokens on `512×512` inputs (4× denser than `ViT-L/16`). Multi-layer `[2, 5, 8, 11]` features build the `1/8` `_ViTPyramidHead` (`[1/4, 1/8, 1/16, 1/32]`, `256ch`).",
        "- **CNN Adapter (`SpatialDetailBranch`)**: Parallel `1/4` (`64ch -> 256ch`) and `1/8` (`128ch -> 256ch`) CNN convolutions merge into the pyramid via learnable channel gates `gamma4, gamma8` before `UPerNetDecoder` (`256ch`).",
        "- **Loss & Training**: `ce_dice_lovasz` (`dice=0.35`, `lovasz=0.30`, `ls=0.03`) + **3-level clinical hierarchical tree loss** (`Epi/Stroma -> Benign/Tumor -> Masked DCIS/Invasive Focal BCE`, `hier_weight=0.25`, `dcis_pos_weight=2.0`) + **5×5-eroded boundary Dice+L1** (`boundary_weight=0.15`), trained with `RoiCropTrainDataset`, wide H&E stain jitter `[0.65, 1.40]`, `AdamW` (`lr=5e-5`, `head_lr×8`, `LLRD=0.85`).",
        "",
        "### 2. `N_final_v3_ensemble` (4 Architectural Families, 7 Models = `2,193.6M` params, Equal `1/7` Blend)",
        "",
        "| Family | Member | Backbone / Decoder | Params (Total / Train) | Special Ingredients | Eval Scale (`tta_slide`) |",
        "|---|---|---|---:|---|---|",
        f"| 1. High-Res / Giant ViT | `N11` ([YAML]({cfg_prefix}/N11_dual_scale_kaiko_vitb8_roicrop_hier.yaml)) | Dual-Scale `Kaiko ViT-B/8` + Adapter + `UPerNet` | `96.3M / 96.3M` | `context_scale=2`, Hier `0.15` + Bnd `0.10` | `1.0 + 0.75` |",
        f"| 1. High-Res / Giant ViT | `N8` ([YAML]({cfg_prefix}/N8_midnight_518_roicrop_hier.yaml)) | `kaiko-ai/midnight` `ViT-g/14` (freeze 30/40) + Adapter + `UPerNet` | `1,146.7M / 293.6M` | `518px`, `RoiCrop`, Hier `0.20` + Bnd `0.15` | `1.0 + 0.75` |",
        f"| 2. `Phikon-v2` ViT-L/16 | `N1` ([YAML]({cfg_prefix}/N1_phikon_v2_adapter.yaml)) | `owkin/phikon-v2` + `SpatialDetailBranch` + `UPerNet` | `313.1M / 313.1M` | `ce_dice_lovasz`, `stain_augment` | `1.0 + 0.75` |",
        f"| 2. `Phikon-v2` ViT-L/16 | `N5` ([YAML]({cfg_prefix}/N5_dual_scale_phikon_v2_roicrop.yaml)) | Dual-Scale `owkin/phikon-v2` (freeze 4/24) + Adapter + `UPerNet` | `314.9M / 263.5M` | `context_scale=2`, `RoiCrop`, Wide H&E | `1.0 + 0.75` |",
        f"| 3. Strip-Attention CNN | `N4` ([YAML]({cfg_prefix}/N4_segnext_roicrop_lovasz.yaml)) | OpenMMLab `MSCAN-S` + `LightHamHead` (`NMF2D`) | `13.9M / 13.9M` | `RoiCrop`, `ce_dice_lovasz` | `1.0` |",
        f"| 4. Large-Kernel CNN | `N6` ([YAML]({cfg_prefix}/N6_dual_scale_convnext_base_roicrop.yaml)) | Dual-Scale `ConvNeXt-Base` (`IN-22k`) + `UPerNet` | `100.5M / 100.5M` | `context_scale=2`, `RoiCrop` | `1.0` |",
        f"| 4. Large-Kernel CNN | `N12` ([YAML]({cfg_prefix}/N12_convnext_large_clip_roicrop_hier.yaml)) | `ConvNeXt-Large CLIP` (`LAION-2B+IN12k`) + `UPerNet` | `208.2M / 208.2M` | `RoiCrop [0.85..1.35]`, Hier + Bnd | `1.0 + 0.75` |",
        "",
        "---",
        "",
        "## Performance Charts & Domain Analysis",
        "",
        f"![Validation Progression]({fig_prefix}/validation_progression.png)",
        "",
        f"![Per-Class Validation IoU]({fig_prefix}/per_class_iou_v3.png)",
        "",
        f"![Held-Out Test Progression]({fig_prefix}/test_progression.png)",
        "",
        f"![Confusion Matrix & Hospital Domain Breakdown]({fig_prefix}/confusion_and_sources.png)",
        "",
        f"![Training Convergence & Model Footprint]({fig_prefix}/training_dynamics.png)",
        "",
        "---",
        "",
        "## Visual ROI Predictions & Error Analysis (`Image | Ground Truth | Prediction`)",
        "",
        "Color legend: **Gray** = Other | **Red** = Invasive tumor | **Blue** = In-situ carcinoma (DCIS) | **Green** = Normal glands | **Dark** = Ignore (`255`). Note smooth seam-free predictions from Gaussian stride-256 sliding windows.",
        "",
        "### Successes: Recovering TCGA DCIS & Preserving Benign Glands",
        "",
        "**1. Validation `roi_0134` (TCGA)** — `v3` recovers the large TCGA DCIS duct (`mIoU 62.05%`, **DCIS `36.06%`** vs `0.00%` in control & `ens_w4` baseline):",
        f"![Val roi_0134 TCGA DCIS Recovery]({prev_val_prefix}/roi_0134.png)",
        "",
        "**2. Validation `roi_0194` (TCGA)** & **Test `roi_0236` (TCGA)** — Crisp solid/cribriform DCIS segmentation (**DCIS `77.15%` Val**, **`73.28%` Test**):",
        f"![Val roi_0194 TCGA DCIS]({prev_val_prefix}/roi_0194.png)",
        f"![Test roi_0236 TCGA DCIS]({prev_tst_prefix}/roi_0236.png)",
        "",
        "**3. Validation `roi_0117` (JB)** & **Test `roi_0056` (RUMC)** — Normal Gland preservation (**Normal IoU `87.2%` Val**, **`77.3%` Test**):",
        f"![Val roi_0117 JB Normal Gland]({prev_val_prefix}/roi_0117.png)",
        f"![Test roi_0056 RUMC Normal Gland]({prev_tst_prefix}/roi_0056.png)",
        "",
        "### Remaining Error Modes on Held-Out Test ROIs",
        "- **`roi_0261` (TCGA Test, `mIoU 27.59%`, `DCIS 16.51%`)**: Large comedo DCIS ducts partially under-voted as Invasive when peripheral duct contour cues are faint.",
        f"![Test roi_0261 Comedo DCIS]({prev_tst_prefix}/roi_0261.png)",
        "- **`roi_0281` (TCGA Test, `mIoU 32.33%`)**: Diffuse clear-cytoplasm/mucinous invasive sheet fractures in clear stroma (CNN/SegNeXt members recover continuity over pure-ViT `N8 27.99%`).",
        f"![Test roi_0281 Clear-Cytoplasm Invasive]({prev_tst_prefix}/roi_0281.png)",
        "- **`roi_0251` (TCGA Test, `mIoU 32.97%`)**: Flattened malignant cells lining necrotic cyst pseudolumen predicted as Normal Gland (main source of TCGA Normal FP).",
        f"![Test roi_0251 Cystic Pseudolumen FP]({prev_tst_prefix}/roi_0251.png)",
        "- **`roi_0244` (JB Test, `mIoU 40.82%`)**: Lower smooth boundary of a circumscribed invasive nest voted DCIS.",
        f"![Test roi_0244 Circumscribed Nest Boundary]({prev_tst_prefix}/roi_0244.png)",
        "",
        "## Issue #4 Ablation K4 (Validation — Source of v3 In situ Gain)",
        "",
        f"Full per-patient & per-patch 4×4 confusion matrices and paired patient bootstrap CIs (`B=2,000`): [`{release_rel}/results/ablation_k4/`]({release_rel}/results/ablation_k4/k4_ablation_summary.json).",
        "",
        "| Ablation Entry (Validation) | mIoU | Other | Invasive | DCIS | Normal | IS→Inv | TCGA mIoU (IS) | RUMC mIoU (IS) | JB mIoU (IS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **`v3` as-is (`1.0+0.75` for 5, `1.0` for 2)** | **62.84%** | 81.4% | 70.2% | **36.8%** | 62.9% | 26.7% | **58.0% (38.5%)** | 62.1% (39.4%) | 64.4% (14.6%) |",
        "| **`v3` Scale `1.0` only (all 7 members)** | 62.22% | 81.4% | 69.6% | 32.5% | **65.4%** | 31.4% | 56.9% (30.5%) | **63.6% (42.1%)** | 64.4% (14.5%) |",
        "| **`N10` Full 3-Level Hier (`hier=0.25`, `1.0+0.75`)** | **59.64%** | 79.0% | 68.6% | **38.2%** | 52.8% | 18.5% | **54.2% (36.7%)** | 58.3% (31.2%) | 79.8% (70.0%) |",
        "| **`N10` No Hier (`hier=0.0`, `1.0+0.75`)** | 58.14% | 79.1% | 66.6% | 33.5% | **53.3%** | **13.1%** | 52.3% (29.2%) | 59.5% (33.9%) | **81.5% (78.2%)** |",
        "| **`N10` DCIS-only Hier (`dcis_only`, `1.0+0.75`)** | 56.84% | 80.6% | 68.7% | 36.2% | 41.8% | 23.6% | 47.2% (33.3%) | 55.4% (30.4%) | 75.4% (75.6%) |",
        "| `N10` Full 3-Level Hier (`1.0` only) | 58.44% | 77.7% | 66.6% | 34.5% | 55.0% | 22.5% | 53.1% (32.0%) | 60.3% (34.3%) | 71.3% (54.7%) |",
        "| `N10` No Hier (`1.0` only) | 56.22% | 78.1% | 64.5% | 29.9% | 52.4% | 16.7% | 50.9% (25.1%) | 61.5% (37.1%) | 72.9% (65.3%) |",
        "| `N10` DCIS-only Hier (`1.0` only) | 55.13% | 80.2% | 68.0% | 30.2% | 42.1% | 30.6% | 44.8% (24.4%) | 55.7% (29.0%) | 75.6% (75.4%) |",
        "",
        "- **Key K4 Findings**: (1) Two-scale inference (`1.0+0.75`) adds `+0.62%` mIoU / `+4.27%` DCIS IoU (`+8.0%` TCGA DCIS) on `v3` while trading `-2.48%` Normal; even at scale `1.0` alone `v3` holds `32.54%` DCIS. (2) Full 3-level hierarchical loss adds `+1.50%` mIoU / `+4.66%` DCIS (`+7.5%` TCGA DCIS) at `1.0+0.75` (`+2.23%` mIoU / `+4.59%` DCIS at `1.0`) over matched `N10` without hierarchy. (3) Using ONLY the DCIS-vs-Invasive term (`dcis_only`) lifts DCIS (`+2.70%` at `ms`) but drops Normal Gland by `-11.48%` (`53.3% -> 41.8%`), showing why the upper two hierarchy levels (Epithelial/Other & Benign/Neoplastic) are essential in a single end-to-end model.",
        "- **Issue #2 FP16 Probabilities**: Exact `N_final_v3_ensemble` Validation (`0.6284`) & Test (`0.5955`) FP16 `(N, 4, 512, 512)` probability arrays and ordered `patch_id` JSON manifests are published in GitHub Release tag **`v3-ensemble-probs`**.",
        "",
        "## Validation Summary",
        "",
        *val_lines,
        "",
        "## Held-Out Test Summary",
        "",
        *test_section,
        "",
        "## Dataset Split",
        "",
        "| Split | Patients | ROIs | Patches | Pixel Share (`Other / Invasive / DCIS / Normal`) |",
        "|---|---:|---:|---:|---|",
        "| Train | 137 | 199 | 3,583 | `62.8% / 33.1% / 3.3% / 0.8%` |",
        "| Validation | 29 | 46 | 764 | `63.1% / 32.9% / 3.2% / 0.8%` |",
        "| Test | 29 | 43 | 766 | `63.0% / 32.9% / 3.3% / 0.8%` |",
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
    parser.add_argument("--commit-message", default="Add Issue #4 K4 ablations (v3 scale-1.0, N10 no-hier & dcis-only), per-patient/patch CMs, and Issue #2 metadata")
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
    if (source_root / "scripts" / "export_issue2_and_issue4.py").is_file():
        shutil.copy2(source_root / "scripts" / "export_issue2_and_issue4.py", release_root / "scripts" / "export_issue2_and_issue4.py")
    k4_src = source_root / "output" / "issue2_issue4"
    if k4_src.is_dir():
        k4_dst = release_root / "results" / "ablation_k4"
        k4_dst.mkdir(parents=True, exist_ok=True)
        for fname in [
            "k4_ablation_summary.json",
            "k4_per_patch_confusion.json",
            "k4_N_final_v3_ensemble_test_ms.json",
            "N_final_v3_ensemble_validation_patch_ids.json",
            "N_final_v3_ensemble_test_patch_ids.json",
        ]:
            fp = k4_src / fname
            if fp.is_file():
                shutil.copy2(fp, k4_dst / fname)
    (release_root / ".gitignore").write_text(
        "Tiger\n.conda-final/\n.cache/\nruns/\noutput/\n*.pt\n*.pth\n*.npy\n__pycache__/\n.pytest_cache/\nlocal_artifacts/\n"
    )

    summary_rows = _collect_runs(source_root, release_root)
    _generate_figures(summary_rows, release_root / "figures", records_dir=release_root / "results" / "records")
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
