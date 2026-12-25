"""English figures: the final model DualPFM-ISE (internal name ens_w7) against N10, the best single model on Validation
of the exp/segnext-fusion track: Kaiko ViT-B/8 with a 1/8 token pyramid head, hierarchical + boundary loss, sliding
windows at scales 1.0 + 0.75, 94.7M parameters (experiments/segnext_fusion_v3_20261214, run N10_kaiko_vitb8_roicrop_hier).

N10's per-pixel predictions are not in the repository, only what its track saved: pooled and per-source confusion
matrices (metrics.json) and per-ROI scores (roi_metrics.csv), Validation and Test, copied into n10_eval/<split>/ from
experiments/segnext_fusion_v3_20261214/results/records/N10_kaiko_vitb8_roicrop_hier/evaluation/<split>_tta_slide_ms/.
So there are no ROI images of N10 and no paired bootstrap of pooled mIoU; the per-ROI comparison resamples patients
over per-ROI mIoU, as docs/results.md Section 10.3 does for v3.

Ours: confusion matrices from the stitched ROIs in ../w7_vs_v3/rois_<split>/pred/ours (scripts/stitch_rois.py), saved
once into ours_cm.json (later runs need neither the data nor the stitched ROIs), and per-ROI scores from
../w7_vs_v3/rois_<split>/summary.csv. Every number is checked against scripts/evaluate.py's JSON for ours and against
N10's own metrics.json. Runs no model; nothing here chooses anything.

    python make_figs_n10.py [--data DIR] [--out DIR]
        writes 01_metrics_val_test.png, 02_recall_precision_iou.png, 03a_confusion_recall.png,
        03b_confusion_precision.png, 04_source_class_iou.png, 05_per_roi.png and numbers.json
"""
import argparse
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
OURS, N10 = "DualPFM-ISE (ours)", "N10: Kaiko ViT-B/8 single model"
C_OURS, C_N = "#257de0", "#f47230"          # categorical slots 1 and 2 of the reference palette
CLASSES = ["Other", "Invasive", "In situ", "Normal gland"]
SHORT = ["Other", "Invasive", "In situ", "Normal"]
SOURCES = ["TCGA", "RUMC", "JB"]
SPLITS = [("validation", "Validation"), ("test", "Test")]
DIV = LinearSegmentedColormap.from_list(
    "ours_n10", ["#c4501a", "#f47230", "#f8b48e", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
SEQ = LinearSegmentedColormap.from_list("seq_grey", ["#ffffff", "#e4e4e4", "#b9b9b9", "#8a8a8a", "#5c5c5c", "#333333"])
numbers = {}


def rois_dir(sp):
    return HERE.parent / "w7_vs_v3" / f"rois_{sp}"


# ------------------------------------------------------------------ metrics from a confusion matrix
def iou(cm):
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1) - tp
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def miou(cm):
    return float(np.nanmean(iou(cm)))


def stats(cm):
    cm = np.asarray(cm, np.int64)
    n = cm.sum()
    tp = np.diag(cm).astype(float)
    po = tp.sum() / n
    pe = float((cm.sum(1).astype(float) * cm.sum(0)).sum()) / float(n) ** 2
    t_tp = cm[1:3, 1:3].sum()
    m3 = np.array([[cm[0, 0], cm[0, 1:3].sum(), cm[0, 3]],
                   [cm[1:3, 0].sum(), cm[1:3, 1:3].sum(), cm[1:3, 3].sum()],
                   [cm[3, 0], cm[3, 1:3].sum(), cm[3, 3]]])
    return {"mIoU": miou(cm), "iou": iou(cm), "recall": tp / np.maximum(cm.sum(1), 1),
            "precision": tp / np.maximum(cm.sum(0), 1), "kappa": (po - pe) / (1 - pe), "acc": po,
            "tumour_dice": 2 * t_tp / (cm[:, 1:3].sum() + cm[1:3, :].sum()), "miou3": miou(m3),
            "is2inv": cm[2, 1] / cm[2].sum()}


# ------------------------------------------------------------------ inputs
def ours_cm():
    f = HERE / "ours_cm.json"
    if not f.exists():
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        rm = pd.read_csv(DATA / "roi_manifest.csv", encoding="utf-8-sig").set_index("roi_id", drop=False)
        out = {}
        for sp, _ in SPLITS:
            cm = {s: np.zeros((4, 4), np.int64) for s in SOURCES + ["all"]}
            for _, r in pd.read_csv(rois_dir(sp) / "summary.csv").iterrows():
                gt = np.asarray(Image.open(DATA / rm.loc[r["roi_id"], "mask_path"])).astype(np.int64)
                p = np.asarray(Image.open(rois_dir(sp) / "pred" / "ours" / f"{r['roi_id']}.png")).astype(np.int64)
                v = gt != 255
                c = np.bincount(gt[v] * 4 + p[v], minlength=16).reshape(4, 4)
                cm[r["source"]] += c
                cm["all"] += c
            out[sp] = {k: v.tolist() for k, v in cm.items()}
        f.write_text(json.dumps(out), encoding="utf-8")
    j = json.load(open(f))
    return {sp: {k: np.array(v, np.int64) for k, v in j[sp].items()} for sp in j}


def n10_cm(sp):
    d = json.load(open(HERE / "n10_eval" / sp / "metrics.json"))
    cm = {"all": np.array(d["confusion_matrix"], np.int64)}
    for s in SOURCES:
        cm[s] = np.array(d["by_source"][s]["confusion_matrix"], np.int64)
    assert abs(miou(cm["all"]) - d["miou"]) < 1e-9, (sp, miou(cm["all"]), d["miou"])
    assert abs(stats(cm["all"])["acc"] - d["pixel_accuracy"]) < 1e-9
    assert (sum(cm[s] for s in SOURCES) == cm["all"]).all()
    return cm, d


CM_O = ours_cm()
CM_N, META_N = {}, {}
for sp, _ in SPLITS:
    CM_N[sp], META_N[sp] = n10_cm(sp)
    assert (CM_O[sp]["all"].sum(1) == CM_N[sp]["all"].sum(1)).all(), "the two do not score the same pixels"
ST = {sp: {"ours": stats(CM_O[sp]["all"]), "n10": stats(CM_N[sp]["all"])} for sp, _ in SPLITS}

ROI = {}
for sp, _ in SPLITS:  # per-ROI scores, and checks against evaluate.py for ours
    ev = json.load(open(HERE.parent / "w7_vs_v3" / f"eval_{ {'validation': 'val'}.get(sp, sp)}_w7_vs_v3.json"))
    so = ev["sources"][next(k for k in ev["sources"] if "final_w7" in k)]
    o = ST[sp]["ours"]
    for a, b in ((o["mIoU"], so["mIoU"]), (o["tumour_dice"], so["tumour_Dice"]), (o["kappa"], so["kappa"]),
                 (o["miou3"], so["mIoU_3class"]), (o["is2inv"], so["insitu_as_invasive"])):
        assert abs(a - b) < 1e-6, (sp, a, b)
    so_roi = pd.read_csv(rois_dir(sp) / "summary.csv")[["roi_id", "patient_id", "source", "ours_mIoU", "valid_px"]]
    nr = pd.read_csv(HERE / "n10_eval" / sp / "roi_metrics.csv")[["roi_id", "miou"]].rename(columns={"miou": "n10_mIoU"})
    m = so_roi.merge(nr, on="roi_id", how="outer", validate="one_to_one")
    assert m.notna().all().all() and len(m) == len(so_roi), sp
    assert abs(m["ours_mIoU"].mean() - so["per_roi"]["mIoU"]) < 1e-3
    ROI[sp] = m


def roi_boot(m, n_boot=2000, seed=0):
    """Mean per-ROI mIoU difference, 95% CI from resampling patients (all ROIs of a drawn patient)."""
    m = m.assign(d=m["ours_mIoU"] - m["n10_mIoU"])
    by = {p: g["d"].tolist() for p, g in m.groupby("patient_id")}
    pats = list(by)
    rng = np.random.default_rng(seed)
    boots = [np.mean([v for p in rng.choice(pats, len(pats)) for v in by[p]]) for _ in range(n_boot)]
    return float(m["d"].mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


NPAT = {sp: ROI[sp]["patient_id"].nunique() for sp, _ in SPLITS}
NROI = {sp: len(ROI[sp]) for sp, _ in SPLITS}
PATIENTS = {sp: ROI[sp].groupby("source")["patient_id"].nunique().to_dict() for sp, _ in SPLITS}


def legend_models(fig, y=0.985):
    handles = [Line2D([], [], marker="o", ls="", color=C_OURS, markersize=8, label=OURS),
               Line2D([], [], marker="o", ls="", color=C_N, markersize=8, label=N10)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, y), ncol=2, frameon=False, fontsize=10)


def dot_pair(ax, i, a, b):
    if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", zorder=0, lw=0)
    ax.plot([a, b], [i - 0.17, i + 0.17], color="#cfcfcf", lw=1, zorder=1)
    for v, y, c in ((a, i - 0.17, C_OURS), (b, i + 0.17, C_N)):
        ax.scatter(v, y, s=64, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color=TXT2, zorder=4)


def gap_text(a, b, low=False):
    if abs(a - b) < 0.01:
        return "tie"
    return f"{'ours' if (a < b if low else a > b) else 'N10'} +{abs(a - b):.3f}"


# ------------------------------------------------------------------ 1. every metric
METRICS = [  # label, getter(stats, roi frame, which), lower is better
    ("mIoU, pooled (primary)", lambda s, r, w: s["mIoU"], False),
    ("Per-ROI mIoU", lambda s, r, w: r[f"{w}_mIoU"].mean(), False),
    ("IoU Other", lambda s, r, w: s["iou"][0], False),
    ("IoU Invasive", lambda s, r, w: s["iou"][1], False),
    ("IoU In situ", lambda s, r, w: s["iou"][2], False),
    ("IoU Normal gland", lambda s, r, w: s["iou"][3], False),
    ("Tumour Dice (tumour vs rest)", lambda s, r, w: s["tumour_dice"], False),
    ("3-class mIoU (In situ merged)", lambda s, r, w: s["miou3"], False),
    ("Cohen's kappa", lambda s, r, w: s["kappa"], False),
    ("Pixel accuracy", lambda s, r, w: s["acc"], False),
    ("In situ called Invasive\n(lower is better)", lambda s, r, w: s["is2inv"], True),
]


def fig_metrics():
    n = len(METRICS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True)
    numbers["metrics"] = {}
    for ax, (sp, title) in zip(axes, SPLITS):
        numbers["metrics"][sp] = {}
        for i, (lab, get, low) in enumerate(METRICS):
            a, b = get(ST[sp]["ours"], ROI[sp], "ours"), get(ST[sp]["n10"], ROI[sp], "n10")
            numbers["metrics"][sp][lab.replace("\n", " ")] = {"ours": float(a), "n10": float(b)}
            dot_pair(ax, i, a, b)
            g = gap_text(a, b, low)
            ax.text(1.03, i, g, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5,
                    color=TXT if g != "tie" else TXT2, fontweight="bold" if i == 0 else "normal", clip_on=False)
        for g in (2, 6, 10):
            ax.axhline(g - 0.5, color="#bdbdbd", lw=0.8)
        ax.set_xlim(0.1, 1.0)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([m[0] for m in METRICS])
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{title}  ({NPAT[sp]} patients, {NROI[sp]} ROIs)", loc="left", fontsize=11.5, color=TXT, pad=8)
        ax.set_xlabel("score (higher is better unless marked)", color=TXT2)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    legend_models(fig)
    v, t = numbers["metrics"]["validation"], numbers["metrics"]["test"]
    k = "mIoU, pooled (primary)"
    fig.suptitle(f"DualPFM-ISE vs the v3 track's best single model: mIoU {v[k]['ours']:.3f} vs {v[k]['n10']:.3f} on "
                 f"Validation, {t[k]['ours']:.3f} vs {t[k]['n10']:.3f} on Test", x=0.0, y=1.02, ha="left",
                 fontsize=12.5, color=TXT)
    fig.text(0.0, -0.05, "Right of each panel: the model ahead and by how much (\"tie\" below 0.01). Our model was "
             "chosen on Validation, N10 too (best single model of its track on Validation).\nSize and speed: ours 5 "
             f"models, 3.91B parameters, 33 min for Validation on an RTX 5090; N10 1 model, 94.7M parameters, "
             f"{META_N['validation']['seconds'] / 60:.0f} min for Validation on its track's GPU (not the same GPU).",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(w_pad=8, rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / "01_metrics_val_test.png")
    plt.close(fig)


# ------------------------------------------------------------------ 2. recall, precision, IoU per class
def fig_rpi():
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True)
    numbers["recall_precision_iou"] = {}
    heads = [("Recall (few misses)", "recall"), ("Precision (few false alarms)", "precision"),
             ("IoU (counts both)", "iou")]
    for row, (sp, title) in enumerate(SPLITS):
        so, sn = ST[sp]["ours"], ST[sp]["n10"]
        share = CM_O[sp]["all"].sum(1) / CM_O[sp]["all"].sum()
        numbers["recall_precision_iou"][sp] = {w: {h: [float(x) for x in s[h]] for _, h in heads}
                                               for w, s in (("ours", so), ("n10", sn))}
        for col, (head, key) in enumerate(heads):
            ax = axes[row, col]
            for k in range(4):
                a, b = so[key][k], sn[key][k]
                dot_pair(ax, k, a, b)
                g = gap_text(a, b)
                ax.text(0.11, k, g, va="center", ha="left", fontsize=8.5, color=TXT if g != "tie" else TXT2,
                        fontweight="bold" if col == 2 else "normal")
            ax.set_xlim(0.1, 1.02)
            ax.set_ylim(3.5, -0.5)
            ax.set_yticks(range(4))
            ax.set_yticklabels([f"{c}\n{100 * share[k]:.1f}% of pixels" for k, c in enumerate(CLASSES)]
                               if col == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.xaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(f"{title} · {head}", loc="left", fontsize=11, color=TXT)
    legend_models(fig)
    fig.suptitle(TITLE_RPI, x=0.0, y=1.02, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.0, -0.02, "IoU = correct / (correct + missed + false alarms), pooled over all pixels of the split.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / "02_recall_precision_iou.png")
    plt.close(fig)


# ------------------------------------------------------------------ 3. confusion matrices, both views
def fig_confusion(view):
    rec = view == "recall"
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4))
    norm_adv = TwoSlopeNorm(vcenter=0, vmin=-20, vmax=20)
    key = "confusion_row_pct" if rec else "confusion_col_pct"
    numbers[key] = {}
    for row, (sp, title) in enumerate(SPLITS):
        P = {}
        for w, cm in (("ours", CM_O[sp]["all"]), ("n10", CM_N[sp]["all"])):
            c = cm.astype(float)
            P[w] = 100 * (c / c.sum(1, keepdims=True) if rec else c / c.sum(0, keepdims=True))
        numbers[key][sp] = {w: P[w].round(2).tolist() for w in P}
        for col, (w, name) in enumerate((("ours", OURS), ("n10", N10))):
            ax = axes[row, col]
            ax.imshow(P[w], cmap=SEQ, vmin=0, vmax=100)
            for i in range(4):
                for j in range(4):
                    v = P[w][i, j]
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10,
                            color="white" if v > 50 else TXT, fontweight="bold" if i == j else "normal")
            ax.set_title(f"{title}: {name}", loc="left", fontsize=11, color=TXT)
        D = P["ours"] - P["n10"]
        adv = np.where(np.eye(4, dtype=bool), D, -D)
        ax = axes[row, 2]
        ax.imshow(adv, cmap=DIV, norm=norm_adv)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, "0.0" if abs(D[i, j]) < 0.05 else f"{D[i, j]:+.1f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(adv[i, j]) > 11 else TXT, fontweight="bold" if i == j else "normal")
        ax.set_title(f"{title}: ours minus N10 (points)", loc="left", fontsize=11, color=TXT)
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
    fig.suptitle(TITLE_CM[view], x=0.02, y=1.0, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.02, -0.03, "Right column: blue cells favour DualPFM-ISE (more correct on the diagonal, fewer errors off "
             "it), orange cells favour N10. Numbers are the plain difference of the two matrices.\n"
             + ("Recall view: rows sum to 100, so it shows misses, not false alarms (03b)."
                if rec else "Precision view: columns sum to 100, so it shows false alarms (03a shows misses)."),
             fontsize=8.5, color=TXT2)
    fig.tight_layout()
    fig.savefig(OUT / ("03a_confusion_recall.png" if rec else "03b_confusion_precision.png"))
    plt.close(fig)


# ------------------------------------------------------------------ 4. by source and class
def fig_source():
    cols = ["mIoU"] + CLASSES
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.6, vmax=0.6)
    numbers["by_source"] = {}
    for ax, (sp, title) in zip(axes, SPLITS):
        numbers["by_source"][sp] = {}
        for r, src in enumerate(SOURCES):
            co, cn = CM_O[sp][src], CM_N[sp][src]
            io, inn = iou(co), iou(cn)
            gt_px = co.sum(1)
            numbers["by_source"][sp][src] = {"ours": [miou(co)] + io.tolist(), "n10": [miou(cn)] + inn.tolist()}
            for c, name in enumerate(cols):
                a, b = (miou(co), miou(cn)) if c == 0 else (io[c - 1], inn[c - 1])
                if c > 0 and gt_px[c - 1] == 0:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#f4f4f4", edgecolor="white",
                                               lw=2, hatch="///", zorder=1))
                    ax.text(c, r, "no such\npixels in truth", ha="center", va="center", fontsize=8, color=TXT2)
                    continue
                d = a - b
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=DIV(norm(d)), edgecolor="white",
                                           lw=2, zorder=1))
                ink, ink2 = ("white", "white") if abs(d) > 0.3 else (TXT, TXT2)
                ax.text(c, r - 0.12, "±0.00" if abs(d) < 0.005 else f"{d:+.2f}", ha="center", va="center",
                        fontsize=11, color=ink, fontweight="bold")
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
    cb.set_label("IoU difference, ours minus N10   (orange: N10 better, blue: DualPFM-ISE better)", color=TXT2)
    cb.outline.set_visible(False)
    fig.suptitle(TITLE_SRC, x=0.06, y=1.1, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.06, -0.06, "Each cell: difference (bold), then ours vs N10. Per-source IoU pools every pixel of that "
             "source; the sources with few patients swing the most.", fontsize=8.5, color=TXT2)
    fig.savefig(OUT / "04_source_class_iou.png")
    plt.close(fig)


# ------------------------------------------------------------------ 5. per ROI
MARK = {"TCGA": "o", "RUMC": "s", "JB": "^"}


def fig_roi():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    numbers["per_roi"] = {}
    for ax, (sp, title) in zip(axes, SPLITS):
        m = ROI[sp]
        d, ci = roi_boot(m)
        better = int((m["ours_mIoU"] > m["n10_mIoU"] + 1e-9).sum())
        worse = int((m["ours_mIoU"] < m["n10_mIoU"] - 1e-9).sum())
        numbers["per_roi"][sp] = {"mean_ours": float(m["ours_mIoU"].mean()), "mean_n10": float(m["n10_mIoU"].mean()),
                                  "delta": d, "ci95": ci, "ours_better": better, "n10_better": worse, "n": len(m)}
        ax.fill_between([0, 1], [0, 1], [1, 1], color="#eaf2fc", zorder=0, lw=0)
        ax.fill_between([0, 1], [0, 0], [0, 1], color="#fdf0e8", zorder=0, lw=0)
        ax.plot([0, 1], [0, 1], color="#8a8a8a", lw=1, zorder=1)
        for src in SOURCES:
            g = m[m["source"] == src]
            ax.scatter(g["n10_mIoU"], g["ours_mIoU"], marker=MARK[src], s=46, color="#4a4a4a", edgecolor="white",
                       linewidth=1, zorder=3, label=f"{src} ({len(g)} ROIs)")
        ax.text(0.03, 0.97, f"ours better: {better} ROIs", transform=ax.transAxes, ha="left", va="top",
                fontsize=9.5, color="#1d5fae")
        ax.text(0.97, 0.03, f"N10 better: {worse} ROIs", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9.5, color="#b5541f")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_aspect("equal")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("N10 per-ROI mIoU", color=TXT2)
        ax.set_ylabel("DualPFM-ISE per-ROI mIoU", color=TXT2)
        ax.set_title(f"{title}: mean {m['ours_mIoU'].mean():.3f} vs {m['n10_mIoU'].mean():.3f}, "
                     f"Δ {d:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f})", loc="left", fontsize=11, color=TXT)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), frameon=False, fontsize=9)
    fig.suptitle(TITLE_ROI, x=0.0, y=1.02, ha="left", fontsize=12.5, color=TXT)
    fig.text(0.0, -0.055, "One point per ROI. Δ is the mean per-ROI difference, 95% CI from resampling patients. "
             "A per-ROI mIoU leaves out classes absent from both truth and prediction, the same rule in both tracks.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "05_per_roi.png")
    plt.close(fig)


# ------------------------------------------------------------------ titles (each states what its figure shows)
def _f(sp, w, key, k=None):
    s = ST[sp][w][key]
    return s if k is None else s[k]


TITLE_RPI = ("Per class, pooled. Test: N10 has the higher In situ recall "
             f"({_f('test', 'n10', 'recall', 2):.2f} vs {_f('test', 'ours', 'recall', 2):.2f}), ours the higher In situ "
             f"precision ({_f('test', 'ours', 'precision', 2):.2f} vs {_f('test', 'n10', 'precision', 2):.2f})"
             if _f('test', 'n10', 'recall', 2) > _f('test', 'ours', 'recall', 2) else
             "Per class, pooled: recall (misses), precision (false alarms) and IoU, which counts both")
TITLE_CM = {
    "recall": "Recall view: % of each TRUE class (rows sum to 100)\n"
              f"True In situ called Invasive: ours {100 * _f('validation', 'ours', 'is2inv'):.0f}% vs N10 "
              f"{100 * _f('validation', 'n10', 'is2inv'):.0f}% on Validation, "
              f"{100 * _f('test', 'ours', 'is2inv'):.0f}% vs {100 * _f('test', 'n10', 'is2inv'):.0f}% on Test",
    "precision": "Precision view: % of each PREDICTED class (columns sum to 100)\n"
                 f"Pixels called In situ that are In situ: ours {100 * _f('validation', 'ours', 'precision', 2):.0f}% "
                 f"vs N10 {100 * _f('validation', 'n10', 'precision', 2):.0f}% on Validation, "
                 f"{100 * _f('test', 'ours', 'precision', 2):.0f}% vs {100 * _f('test', 'n10', 'precision', 2):.0f}% "
                 "on Test",
}
TITLE_SRC = "IoU by source and class, ours minus N10"
TITLE_ROI = "Per ROI: DualPFM-ISE against N10 (above the line: ours better)"

fig_metrics()
fig_rpi()
fig_confusion("recall")
fig_confusion("precision")
fig_source()
fig_roi()
(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: numbers[k] for k in ("per_roi",)}, indent=1))
for sp, _ in SPLITS:
    print(sp, {w: {k: (round(float(v), 4) if np.ndim(v) == 0 else [round(float(x), 3) for x in v])
                   for k, v in ST[sp][w].items()} for w in ST[sp]})
print("wrote", sorted(p.name for p in OUT.iterdir()))
