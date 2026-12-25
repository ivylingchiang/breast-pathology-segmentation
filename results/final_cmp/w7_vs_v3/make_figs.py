"""English figures: the final model DualPFM-ISE (internal name ens_w7) against the SegNeXt fusion v3 ensemble of the
exp/segnext-fusion track (N_final_v3_ensemble). The figures use no internal model names.

Reads only saved files and runs no model (CPU only). Run it on the GPU machine from ~/final_cmp/w7_vs_v3/, which holds:
    eval_{val,test}_w7_vs_v3.json          scripts/evaluate.py ~/final_w7/out --baseline ~/final_cmp/v3/pred_<split>
    rois_{validation,test}/                scripts/stitch_rois.py --pred ours=... --pred v3=... --no-figures
and the dataset (ROI masks and images, --data).

    python make_figs.py [--data DIR] [--out DIR]
        writes into --out (default ./figs):
        01_metrics_val_test.png       every metric, both models, Validation and Test
        02_paired_differences.png     ours - v3 with 95% paired patient-bootstrap CIs
        03_source_class_iou.png       IoU difference by source and class
        04a_confusion_recall.png      confusion matrices as % of each true class (misses)
        04b_confusion_precision.png   the same as % of each predicted class (false alarms)
        04c_recall_precision_iou.png  recall, precision and IoU per class: the two halves of IoU
        05_roi_examples.jpg           whole ROIs where the two differ most, in each direction
        numbers.json                  every number drawn
Both models' Test numbers were measured before (2026-12-19 and 2026-12-20); nothing here chooses anything.
"""
import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(Path.home() / "ML2026-Pathology-Segmentation" / "data" / "TIGER_4class_student"))
ap.add_argument("--out", default=str(HERE / "figs"))
ARGS = ap.parse_args()
DATA, OUT = Path(ARGS.data), Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": "#c8c8c8",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "#333333",
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
OURS, V3 = "DualPFM-ISE (ours)", "SegNeXt fusion v3"
C_OURS, C_V3 = "#257de0", "#f47230"          # categorical slots 1 and 2 of the reference palette
CLASSES = ["Other", "Invasive", "In situ", "Normal gland"]
SOURCES = ["TCGA", "RUMC", "JB"]
SPLITS = [("validation", "Validation"), ("test", "Test")]
# diverging: blue = favours ours, orange = favours v3, grey midpoint, equal steps per arm
DIV = LinearSegmentedColormap.from_list(
    "ours_v3", ["#c4501a", "#f47230", "#f8b48e", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
SEQ = LinearSegmentedColormap.from_list("seq_grey", ["#ffffff", "#e4e4e4", "#b9b9b9", "#8a8a8a", "#5c5c5c", "#333333"])
# class colours of the docs, deck and stitched-ROI figures (scripts/stitch_rois.py)
CLASS_RGB = {0: (166, 166, 160), 1: (224, 72, 72), 2: (42, 122, 216), 3: (0, 128, 0), 255: (38, 38, 38)}
ERROR_RGB = (255, 0, 200)
numbers = {}


# ------------------------------------------------------------------ inputs
def load_eval(split):
    d = json.load(open(HERE / f"eval_{ {'validation': 'val'}.get(split, split)}_w7_vs_v3.json"))
    ours = next(k for k in d["sources"] if "final_w7" in k)
    v3 = next(k for k in d["sources"] if "v3" in k)
    return d["sources"][ours], d["sources"][v3], d["deltas"][ours]


EV = {sp: load_eval(sp) for sp, _ in SPLITS}
RM = pd.read_csv(DATA / "roi_manifest.csv", encoding="utf-8-sig").set_index("roi_id", drop=False)
SUMM = {sp: pd.read_csv(HERE / f"rois_{sp}" / "summary.csv") for sp, _ in SPLITS}


def read_png(p):
    return np.asarray(Image.open(p))


def confusions(split):
    """Pooled and per-source 4x4 confusion matrices of both models from the stitched ROIs (valid pixels only)."""
    cm = {m: {s: np.zeros((4, 4), np.int64) for s in SOURCES + ["all"]} for m in ("ours", "v3")}
    for _, r in SUMM[split].iterrows():
        rid, src = r["roi_id"], r["source"]
        gt = read_png(DATA / RM.loc[rid, "mask_path"]).astype(np.int64)
        valid = gt != 255
        ok = {}
        for m in ("ours", "v3"):
            p = read_png(HERE / f"rois_{split}" / "pred" / m / f"{rid}.png").astype(np.int64)
            c = np.bincount(gt[valid] * 4 + p[valid], minlength=16).reshape(4, 4)
            cm[m][src] += c
            cm[m]["all"] += c
            ok[m] = valid & (p == gt)
        NET[split][rid] = int((ok["ours"] & ~ok["v3"]).sum()) - int((ok["v3"] & ~ok["ours"]).sum())
    return cm


def iou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


NET = {sp: {} for sp, _ in SPLITS}  # roi -> pixels only ours right minus pixels only v3 right
CM = {sp: confusions(sp) for sp, _ in SPLITS}
for sp, _ in SPLITS:  # the stitched pooled scores must equal evaluate.py's
    for m, s in (("ours", EV[sp][0]), ("v3", EV[sp][1])):
        got = float(np.nanmean(iou(CM[sp][m]["all"])))
        assert abs(got - s["mIoU"]) < 1e-6, (sp, m, got, s["mIoU"])
PATIENTS = {sp: SUMM[sp].groupby("source")["patient_id"].nunique().to_dict() for sp, _ in SPLITS}
NPAT = {sp: SUMM[sp]["patient_id"].nunique() for sp, _ in SPLITS}
NROI = {sp: len(SUMM[sp]) for sp, _ in SPLITS}


# ------------------------------------------------------------------ 1. every metric, both models
METRICS = [  # label, getter, lower is better
    ("mIoU, pooled (primary)", lambda s: s["mIoU"], False),
    ("Per-ROI mIoU", lambda s: s["per_roi"]["mIoU"], False),
    ("Per-patient mIoU", lambda s: s["per_patient"]["mIoU"], False),
    ("IoU Other", lambda s: s["IoU_0"], False),
    ("IoU Invasive", lambda s: s["IoU_1"], False),
    ("IoU In situ", lambda s: s["IoU_2"], False),
    ("IoU Normal gland", lambda s: s["IoU_3"], False),
    ("Tumour Dice (tumour vs rest)", lambda s: s["tumour_Dice"], False),
    ("Cohen's kappa", lambda s: s["kappa"], False),
    ("Boundary F1 (16 px)", lambda s: s["regions"]["mBF"], False),
    ("In situ lesion F1", lambda s: s["regions"]["lesion_F1_2"], False),
    ("In situ called Invasive\n(lower is better)", lambda s: s["insitu_as_invasive"], True),
]
GROUP_BREAKS = [3, 7, 10]  # separators after these rows


def fig_metrics():
    n = len(METRICS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.6), sharey=True)
    numbers["metrics"] = {}
    for ax, (sp, title) in zip(axes, SPLITS):
        so, sv, _ = EV[sp]
        numbers["metrics"][sp] = {}
        for i, (lab, get, low) in enumerate(METRICS):
            a, b = get(so), get(sv)
            numbers["metrics"][sp][lab.replace("\n", " ")] = {"ours": a, "v3": b}
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", zorder=0, lw=0)
            ax.plot([a, b], [i - 0.17, i + 0.17], color="#cfcfcf", lw=1, zorder=1)
            for v, y, c in ((a, i - 0.17, C_OURS), (b, i + 0.17, C_V3)):
                ax.scatter(v, y, s=64, color=c, edgecolor="white", linewidth=1.5, zorder=3)
                ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color=TXT2, zorder=4)
            better_ours = (a < b) if low else (a > b)
            gap = f"{'ours' if better_ours else 'v3'} +{abs(a - b):.3f}" if abs(a - b) >= 0.01 else "tie"
            ax.text(1.03, i, gap, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5,
                    color=TXT if gap != "tie" else TXT2, fontweight="bold" if i == 0 else "normal", clip_on=False)
        for g in GROUP_BREAKS:
            ax.axhline(g - 0.5, color="#bdbdbd", lw=0.8)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([m[0] for m in METRICS])
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{title}  ({NPAT[sp]} patients, {NROI[sp]} ROIs)", loc="left", fontsize=11.5, color=TXT, pad=8)
        ax.set_xlabel("score (higher is better unless marked)", color=TXT2)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    handles = [Line2D([], [], marker="o", ls="", color=C_OURS, markersize=8, label=OURS),
               Line2D([], [], marker="o", ls="", color=C_V3, markersize=8, label=V3)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.985), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Tied on Test mIoU; ours ahead per ROI and on In situ, SegNeXt fusion v3 ahead on Other, Invasive "
                 "and tumour Dice", x=0.0, y=1.02, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.0, -0.035, "Right of each panel: the model ahead and by how much (\"tie\" below 0.01). "
             "Validation chose our final model, so its Validation scores are optimistic.", fontsize=8.5, color=TXT2)
    fig.tight_layout(w_pad=8, rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "01_metrics_val_test.png")
    plt.close(fig)


# ------------------------------------------------------------------ 2. paired differences
DELTAS = [  # label, key, sign (+1: positive = ours better)
    ("mIoU, pooled (primary)", "mIoU", 1),
    ("Per-ROI mIoU", "roi_mIoU", 1),
    ("Per-patient mIoU", "patient_mIoU", 1),
    ("Worst-10% ROI mIoU", "roi_mIoU_worst10", 1),
    ("IoU Other", "IoU_0", 1),
    ("IoU Invasive", "IoU_1", 1),
    ("IoU In situ", "IoU_2", 1),
    ("IoU Normal gland", "IoU_3", 1),
    ("Tumour Dice", "tumour_Dice", 1),
    ("3-class mIoU (In situ merged)", "mIoU_3class", 1),
    ("Boundary F1 (16 px)", "mBF", 1),
    ("Fewer In situ called Invasive", "insitu_as_invasive", -1),
]


def fig_deltas():
    n = len(DELTAS)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7), sharey=True)
    numbers["deltas"] = {}
    lo, hi = -0.32, 0.40
    for ax, (sp, title) in zip(axes, SPLITS):
        dl = EV[sp][2]
        numbers["deltas"][sp] = {}
        ax.axvspan(lo, 0, color="#fdf0e8", zorder=0, lw=0)
        ax.axvspan(0, hi, color="#eaf2fc", zorder=0, lw=0)
        ax.axvline(0, color="#8a8a8a", lw=1, zorder=1)
        for i, (lab, key, sign) in enumerate(DELTAS):
            d = dl[key]
            v = sign * d["delta"]
            c0, c1 = sorted(sign * np.array(d["ci95"]))
            excl = c0 > 0 or c1 < 0
            numbers["deltas"][sp][lab] = {"delta": v, "ci95": [c0, c1], "ci_excludes_0": bool(excl)}
            col = C_OURS if v > 0 else C_V3
            ax.plot([max(c0, lo), min(c1, hi)], [i, i], color="#555555", lw=1.6, zorder=2, solid_capstyle="round")
            ax.scatter(v, i, s=70, zorder=3, color=col if excl else "white", edgecolor=col, linewidth=2)
            ax.text(1.02, i, f"{v:+.3f}  [{c0:+.3f}, {c1:+.3f}]", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=8.5, color=TXT,
                    fontweight="bold" if excl else "normal", clip_on=False)
        for g in (4, 8, 11):
            ax.axhline(g - 0.5, color="#d0d0d0", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([d[0] for d in DELTAS])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_xlabel("difference, ours minus v3 (In situ called Invasive: v3 minus ours)", color=TXT2)
        ax.set_title(title, loc="left", fontsize=11.5, color=TXT, pad=24)
        ax.text(-0.01, -0.62, "← v3 better", fontsize=9, color="#b5541f", va="bottom", ha="right")
        ax.text(0.01, -0.62, "ours better →", fontsize=9, color="#1d5fae", va="bottom", ha="left")
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    fig.suptitle(f"Paired difference per metric ({OURS} minus {V3}), with 95% CI from resampling patients",
                 x=0.0, y=1.03, ha="left",
                 fontsize=12.5, color=TXT)
    fig.text(0.0, -0.04, "Filled dot and bold numbers: the CI excludes 0. Hollow dot: the CI includes 0 (no clear "
             "winner). Only mIoU decides; the other metrics explain where the difference comes from.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(w_pad=14)
    fig.savefig(OUT / "02_paired_differences.png")
    plt.close(fig)


# ------------------------------------------------------------------ 3. by source and class
def fig_source():
    cols = ["mIoU"] + CLASSES
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.6, vmax=0.6)
    numbers["by_source"] = {}
    for ax, (sp, title) in zip(axes, SPLITS):
        so, sv, _ = EV[sp]
        numbers["by_source"][sp] = {}
        for r, src in enumerate(SOURCES):
            gt_px = CM[sp]["ours"][src].sum(1)
            numbers["by_source"][sp][src] = {}
            for c, name in enumerate(cols):
                key = "mIoU" if c == 0 else f"IoU_{c - 1}"
                a, b = so["per_source"][src][key], sv["per_source"][src][key]
                numbers["by_source"][sp][src][name] = {"ours": a, "v3": b}
                no_gt = c > 0 and gt_px[c - 1] == 0
                if no_gt:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#f4f4f4", edgecolor="white",
                                               lw=2, hatch="///", zorder=1))
                    ax.text(c, r, "no such\npixels in truth", ha="center", va="center", fontsize=8, color=TXT2)
                    continue
                d = a - b
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=DIV(norm(d)), edgecolor="white",
                                           lw=2, zorder=1))
                ink = "white" if abs(d) > 0.3 else TXT
                ink2 = "white" if abs(d) > 0.3 else TXT2
                ax.text(c, r - 0.12, "±0.00" if abs(d) < 0.005 else f"{d:+.2f}", ha="center", va="center", fontsize=11, color=ink,
                        fontweight="bold")
                ax.text(c, r + 0.22, f"{a:.2f} vs {b:.2f}", ha="center", va="center", fontsize=8, color=ink2)
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_ylim(len(SOURCES) - 0.5, -0.5)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(["mIoU"] + [f"IoU\n{c}" for c in CLASSES])
        ax.set_yticks(range(len(SOURCES)))
        ax.set_yticklabels([f"{s}\n{PATIENTS[sp].get(s, 0)} patients" for s in SOURCES])
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11.5, color=TXT, pad=28)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=50)
    cb.set_label(f"IoU difference, ours minus v3   (orange: {V3} better, blue: DualPFM-ISE better)", color=TXT2)
    cb.outline.set_visible(False)
    fig.suptitle("By source: ours leads on RUMC and on JB's In situ (Validation); v3 leads on TCGA In situ "
                 "(Validation)\nand TCGA Normal gland (Test)", x=0.06, y=1.1, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.06, -0.06, "Each cell: difference (bold), then ours vs v3. Per-source IoU pools every pixel of that "
             "source; the source with few patients swings the most.", fontsize=8.5, color=TXT2)
    fig.savefig(OUT / "03_source_class_iou.png")
    plt.close(fig)


# ------------------------------------------------------------------ 4. confusion matrices, both halves of IoU
SHORT = ["Other", "Invasive", "In situ", "Normal"]


def class_rpi(cm):
    """Per class: recall (few misses), precision (few false alarms), IoU (counts both)."""
    tp = np.diag(cm).astype(float)
    return tp / cm.sum(1), tp / cm.sum(0), tp / (cm.sum(0) + cm.sum(1) - tp)


def fig_confusion(view):
    """view 'recall': % of each true class (rows sum to 100); 'precision': % of each predicted class (columns)."""
    rec = view == "recall"
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4))
    norm_adv = TwoSlopeNorm(vcenter=0, vmin=-20, vmax=20)
    key = "confusion_row_pct" if rec else "confusion_col_pct"
    numbers[key] = {}
    for row, (sp, title) in enumerate(SPLITS):
        P = {}
        for m in ("ours", "v3"):
            c = CM[sp][m]["all"].astype(float)
            P[m] = 100 * (c / c.sum(1, keepdims=True) if rec else c / c.sum(0, keepdims=True))
        numbers[key][sp] = {m: P[m].round(2).tolist() for m in P}
        for col, (m, name) in enumerate((("ours", OURS), ("v3", V3))):
            ax = axes[row, col]
            ax.imshow(P[m], cmap=SEQ, vmin=0, vmax=100)
            for i in range(4):
                for j in range(4):
                    v = P[m][i, j]
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10,
                            color="white" if v > 50 else TXT, fontweight="bold" if i == j else "normal")
            ax.set_title(f"{title}: {name}", loc="left", fontsize=11, color=TXT)
        # advantage: more correct on the diagonal, fewer errors off it -> blue (ours) / orange (v3)
        D = P["ours"] - P["v3"]
        adv = np.where(np.eye(4, dtype=bool), D, -D)
        ax = axes[row, 2]
        ax.imshow(adv, cmap=DIV, norm=norm_adv)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{D[i, j]:+.1f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(adv[i, j]) > 11 else TXT, fontweight="bold" if i == j else "normal")
        ax.set_title(f"{title}: ours minus v3 (points)", loc="left", fontsize=11, color=TXT)
        for ax in axes[row]:
            ax.set_xticks(range(4))
            ax.set_xticklabels(SHORT)
            ax.set_yticks(range(4))
            ax.set_yticklabels(SHORT)
            ax.set_xlabel("predicted", color=TXT2)
            ax.set_ylabel("true", color=TXT2)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    pv, pt = numbers[key]["validation"], numbers[key]["test"]
    if rec:
        head = ("Recall view: % of each TRUE class (rows sum to 100). It shows misses, not false alarms "
                "(those are in 04b).\n"
                f"Test: v3 calls {pt['v3'][2][1]:.0f}% of true In situ Invasive (ours {pt['ours'][2][1]:.0f}%), "
                f"ours calls {pt['ours'][2][0]:.0f}% of it Other (v3 {pt['v3'][2][0]:.0f}%), and ours misses more "
                f"Invasive as Other ({pt['ours'][1][0]:.0f}% vs {pt['v3'][1][0]:.0f}%)")
        foot = ("Right column: blue cells favour DualPFM-ISE (more correct on the diagonal, fewer errors off it), "
                "orange cells favour SegNeXt fusion v3.\nIn situ and Normal gland are small (about 3% and 1% of the "
                "pixels), so a 0.3-point cell in the Other row can hold more pixels than a 5-point cell in their rows.")
    else:
        head = ("Precision view: % of each PREDICTED class (columns sum to 100). It shows false alarms.\n"
                f"Of the pixels each model calls In situ, ours is right on {pt['ours'][2][2]:.0f}% on Test "
                f"(v3 {pt['v3'][2][2]:.0f}%) and {pv['ours'][2][2]:.0f}% on Validation (v3 {pv['v3'][2][2]:.0f}%); "
                f"Normal gland {pt['ours'][3][3]:.0f}% vs {pt['v3'][3][3]:.0f}% and "
                f"{pv['ours'][3][3]:.0f}% vs {pv['v3'][3][3]:.0f}%")
        foot = ("Right column: blue cells favour DualPFM-ISE (more correct on the diagonal, fewer errors off it), "
                "orange cells favour SegNeXt fusion v3. Numbers are the plain difference of the two matrices.")
    fig.suptitle(head, x=0.02, y=1.04, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.02, -0.03 if rec else -0.02, foot, fontsize=8.5, color=TXT2)
    fig.tight_layout()
    fig.savefig(OUT / ("04a_confusion_recall.png" if rec else "04b_confusion_precision.png"))
    plt.close(fig)


def fig_rpi():
    """Recall, precision and IoU per class, both models, both splits: the two halves IoU is made of."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
    numbers["recall_precision_iou"] = {}
    heads = ["Recall (few misses)", "Precision (few false alarms)", "IoU (counts both)"]
    for row, (sp, title) in enumerate(SPLITS):
        r = {m: class_rpi(CM[sp][m]["all"]) for m in ("ours", "v3")}
        cm = CM[sp]["ours"]["all"]
        share = cm.sum(1) / cm.sum()
        numbers["recall_precision_iou"][sp] = {
            m: {h: [float(x) for x in r[m][i]] for i, h in enumerate(("recall", "precision", "iou"))} for m in r}
        for col, head in enumerate(heads):
            ax = axes[row, col]
            for k in range(4):
                a, b = r["ours"][col][k], r["v3"][col][k]
                if k % 2 == 0:
                    ax.axhspan(k - 0.5, k + 0.5, color="#f6f6f6", zorder=0, lw=0)
                ax.plot([a, b], [k - 0.17, k + 0.17], color="#cfcfcf", lw=1, zorder=1)
                for v, y, c in ((a, k - 0.17, C_OURS), (b, k + 0.17, C_V3)):
                    ax.scatter(v, y, s=64, color=c, edgecolor="white", linewidth=1.5, zorder=3)
                    ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color=TXT2, zorder=4)
                gap = f"{'ours' if a > b else 'v3'} +{abs(a - b):.3f}" if abs(a - b) >= 0.01 else "tie"
                ax.text(0.11, k, gap, va="center", ha="left", fontsize=8.5,
                        color=TXT if gap != "tie" else TXT2, fontweight="bold" if col == 2 else "normal")
            ax.set_xlim(0.1, 1.02)
            ax.set_ylim(3.5, -0.5)
            ax.set_yticks(range(4))
            ax.set_yticklabels([f"{c}\n{100 * share[k]:.1f}% of pixels" for k, c in enumerate(CLASSES)]
                               if col == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.xaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{title} · {head}", loc="left", fontsize=11, color=TXT)
    handles = [Line2D([], [], marker="o", ls="", color=C_OURS, markersize=8, label=OURS),
               Line2D([], [], marker="o", ls="", color=C_V3, markersize=8, label=V3)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.985), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("v3 misses less (recall), ours raises fewer false alarms (precision); IoU counts both, and on Test "
                 "each model wins two classes", x=0.0, y=1.02, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.0, -0.02, "IoU = correct / (correct + missed + false alarms). Pooled over all pixels of the split. "
             "The confusion matrices in 04a show the recall half only, 04b the precision half.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "04c_recall_precision_iou.png")
    plt.close(fig)


# ------------------------------------------------------------------ 5. ROI examples
def colorize(lab):
    out = np.empty(lab.shape + (3,), np.uint8)
    out[:] = CLASS_RGB[255]
    for k in range(4):
        out[lab == k] = CLASS_RGB[k]
    return out


def diff_map(img, gt, po, pv):
    grey = np.asarray(Image.fromarray(img).convert("L"), np.float32)
    out = np.repeat((grey * 0.3 + 255 * 0.7)[..., None], 3, axis=2)
    valid = gt != 255
    ok_o, ok_v = valid & (po == gt), valid & (pv == gt)
    out[ok_o & ~ok_v] = np.array(matplotlib.colors.to_rgb(C_OURS)) * 255
    out[ok_v & ~ok_o] = np.array(matplotlib.colors.to_rgb(C_V3)) * 255
    out[valid & ~ok_o & ~ok_v] = ERROR_RGB
    out[~valid] = CLASS_RGB[255]
    return out.astype(np.uint8)


def shrink(a, size, nearest):
    return np.asarray(Image.fromarray(a).resize(size, Image.NEAREST if nearest else Image.LANCZOS))


def pick_rois():
    """Per split, among ROIs whose ground truth is at least 1% tumour (Invasive or In situ), the ROI with the largest
    share of pixels that only ours gets right (net of those only v3 gets right), and the one with the largest share
    the other way. Pixels, not per-ROI mIoU: one small blob of a class absent from an ROI halves its mIoU without
    saying much. Share of the ROI, not pixel count: otherwise the largest TCGA ROIs always win."""
    picks = []
    for sp, title in SPLITS:
        s = SUMM[sp].copy()
        s = s[s["gt_share_1"] + s["gt_share_2"] >= 0.01]
        s["net"] = s["roi_id"].map(NET[sp])
        s["share"] = s["net"] / s["valid_px"]
        for row, who in ((s.loc[s["share"].idxmax()], "ours"), (s.loc[s["share"].idxmin()], "v3")):
            picks.append((sp, title, row, who))
    return picks


def fig_rois():
    picks = pick_rois()
    numbers["roi_examples"] = []
    fig, axes = plt.subplots(len(picks), 5, figsize=(17, 3.6 * len(picks)))
    heads = ["Image", "Ground truth", OURS, V3, "Where they differ"]
    for r, (sp, title, row, who) in enumerate(picks):
        rid = row["roi_id"]
        gt = read_png(DATA / RM.loc[rid, "mask_path"])
        img = read_png(DATA / RM.loc[rid, "image_path"])[..., :3]
        po = read_png(HERE / f"rois_{sp}" / "pred" / "ours" / f"{rid}.png")
        pv = read_png(HERE / f"rois_{sp}" / "pred" / "v3" / f"{rid}.png")
        H, W = gt.shape
        k = 700 / max(H, W)
        size = (max(1, round(W * k)), max(1, round(H * k)))
        tiles = [shrink(img, size, False), shrink(colorize(gt), size, True), shrink(colorize(po), size, True),
                 shrink(colorize(pv), size, True), shrink(diff_map(img, gt, po, pv), size, True)]
        valid = gt != 255
        present = [CLASSES[c] for c in range(4) if (gt == c).sum() > 0.01 * valid.sum()]
        net_share = row["net"] / max(1, int(valid.sum()))
        numbers["roi_examples"].append({"split": sp, "roi_id": rid, "source": row["source"], "net_px": int(row["net"]),
                                        "net_share": net_share, "ours_mIoU": row["ours_mIoU"],
                                        "v3_mIoU": row["v3_mIoU"]})
        for c, (ax, t) in enumerate(zip(axes[r], tiles)):
            ax.imshow(t)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                lead = "ours" if who == "ours" else "v3"
                ax.set_ylabel(f"{title} · {row['source']}\n{rid}\n{lead} ahead most\n"
                              f"({100 * abs(net_share):.0f}% of pixels)", fontsize=10, color=TXT,
                              rotation=0, ha="right", va="center", labelpad=12)
            if c == 1:
                ax.set_title("Ground truth: " + ", ".join(present), fontsize=9, color=TXT2, loc="left")
            if c == 2:
                ax.set_title(f"{OURS}: mIoU {row['ours_mIoU']:.2f}", fontsize=9.5, color=TXT, loc="left")
            if c == 3:
                ax.set_title(f"{V3}: mIoU {row['v3_mIoU']:.2f}", fontsize=9.5, color=TXT, loc="left")
            if r == 0 and c in (0, 4):
                ax.set_title(heads[c], fontsize=10, color=TXT, loc="left")
    legend = [Patch(color=np.array(CLASS_RGB[k]) / 255, label=CLASSES[k]) for k in range(4)]
    legend += [Patch(color=np.array(CLASS_RGB[255]) / 255, label="Not annotated")]
    legend2 = [Patch(color=C_OURS, label="only ours correct"), Patch(color=C_V3, label="only v3 correct"),
               Patch(color=np.array(ERROR_RGB) / 255, label="both wrong"),
               Patch(color="#d6d6d6", label="both correct")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.12, -0.012), ncol=5, frameon=False, fontsize=9.5,
               title="Classes", title_fontsize=9.5, alignment="left")
    fig.legend(handles=legend2, loc="lower right", bbox_to_anchor=(0.99, -0.012), ncol=4, frameon=False,
               fontsize=9.5, title="Where they differ", title_fontsize=9.5, alignment="left")
    fig.suptitle("Whole ROIs where the two models differ most, in each direction (largest net share of pixels "
                 "that only one model gets right, among ROIs with tumour)",
                 x=0.12, y=1.0, ha="left", fontsize=12.5, color=TXT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.985))
    fig.savefig(OUT / "05_roi_examples.jpg", dpi=130, pil_kwargs={"quality": 88})
    plt.close(fig)


fig_metrics()
fig_deltas()
fig_source()
fig_confusion("recall")
fig_confusion("precision")
fig_rpi()
fig_rois()
(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")
print("wrote", sorted(p.name for p in OUT.iterdir()))
