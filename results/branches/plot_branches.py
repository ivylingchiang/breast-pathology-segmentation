"""Per-class IoU bars and confusion matrices: ens_w4 against the best entry of every other branch.

Figures:
  docs/figures/branches_iou.png        per-class IoU + mIoU, Validation (6 entries) and Test (2 entries)
  docs/figures/branches_confusion.png  row-normalised confusion matrices, the entries that saved one
Table:
  results/branches/branch_best_iou.csv every plotted number, with where it comes from

Sources (fetch the branches first: git fetch origin):
  ens_w4                results/ensembles/ens_w4/metrics_validation.json, results/test/final_metrics_test.json
  N_final_v3_ensemble   exp/segnext-fusion @ 6263cd7, .../N_final_v3_ensemble/evaluation/{validation,test}/metrics.json
  b branches            README / docs tables at the commits below (no confusion matrix or predictions pushed)

Run from the repository root (needs matplotlib):
  python results/branches/plot_branches.py
"""
import csv
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CLASSES = ["Other", "Invasive", "In situ", "Normal gland"]
SEG_COMMIT = "6263cd7"  # exp/segnext-fusion, 2026-12-14 ("v3")
SEG_DIR = "experiments/segnext_fusion_v3_20261214/results/records/N_final_v3_ensemble/evaluation/"

# --- palette (dataviz reference instance, light mode) -----------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.facecolor": SURFACE,
})


# --- data ---------------------------------------------------------------------------------

def iou_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    return tp / (cm.sum(0) + cm.sum(1) - tp)


def git_show_json(path):
    out = subprocess.run(["git", "show", f"{SEG_COMMIT}:{path}"], check=True, capture_output=True,
                         text=True, encoding="utf-8").stdout
    return json.loads(out)


def with_cm(name, branch, desc, cm, source):
    iou = iou_from_cm(cm)
    return {"name": name, "branch": branch, "desc": desc, "iou": list(iou), "mIoU": float(iou.mean()),
            "cm": np.asarray(cm, dtype=np.float64), "source": source, "note": ""}


def readme_entry(name, branch, desc, iou, miou, source, note=""):
    return {"name": name, "branch": branch, "desc": desc, "iou": iou, "mIoU": miou, "cm": None,
            "source": source, "note": note}


def load():
    ours_val = json.load(open("results/ensembles/ens_w4/metrics_validation.json", encoding="utf-8"))
    ours_test = json.load(open("results/test/final_metrics_test.json", encoding="utf-8"))
    seg_val = git_show_json(SEG_DIR + "validation/metrics.json")
    seg_test = git_show_json(SEG_DIR + "test/metrics.json")
    ours_desc = "UNI2-h + H-optimus-0\n2-model ensemble, TTA"
    seg_desc = "7-model ensemble\nmulti-scale TTA"
    val = [
        with_cm("ens_w4", "results-w4 (ours)", ours_desc, ours_val["confusion_matrix"],
                "results/ensembles/ens_w4/metrics_validation.json"),
        with_cm("N_final_v3_ensemble", "exp/segnext-fusion", seg_desc, seg_val["confusion_matrix"],
                f"{SEG_COMMIT}:{SEG_DIR}validation/metrics.json"),
        # B3 3-seed means + this entry's deltas, "Must-check metrics" table (best.pt, plain, evaluate.py)
        readme_entry("m1m3_b2recipe", "exp/b3-mods-v2", "SegFormer MiT-B2\n3-seed mean",
                     [0.802 - 0.006, 0.634 - 0.012, 0.103 + 0.057, 0.308 + 0.171], 0.462 + 0.052,
                     "45c9d54:README.md, Must-check metrics (B3 + delta M1 + M3 (B2 recipe))"),
        # seed 42, pooled pixel metrics table (best.pt, plain, evaluate.py)
        readme_entry("b3_m2_m3", "exp/b3", "SegFormer MiT-B2\nseed 42",
                     [0.797, 0.657, 0.173, 0.392], 0.505,
                     "92fcea6:docs/b3_validation_seed42_full_metrics.txt, Pooled pixel metrics"),
        # b2_base 3-seed means + deltas (best.pt, plain, evaluate.py); Other IoU is not in the table
        readme_entry("b2_m13_samp_hed", "b2-experiments", "DeepLabV3+ R34\n3-seed mean",
                     [None, 0.608 - 0.057, 0.081 + 0.041, 0.274 + 0.209], 0.433 + 0.049,
                     "0d419c3:README.md, Must-check metrics (b2_base + delta M1 + M3)",
                     note="Other IoU derived as 4 x mIoU - the other three (rounding: ±0.005)"),
        # training log only: stable IoU = mean of the last 6 epochs, 3-seed mean
        readme_entry("uc2", "b1-experiments", "U-Net R34\n3-seed mean",
                     [0.781, 0.595, 0.103, 0.283], 0.441,
                     "fa69eb0:README.md, Combined runs (uc2 mean ± std row)",
                     note="training-log stable IoU (last 6 epochs); best-epoch mIoU 0.473 has no per-class values"),
    ]
    b2 = val[4]
    b2["iou"][0] = 4 * b2["mIoU"] - sum(b2["iou"][1:])
    test = [
        with_cm("ens_w4", "results-w4 (ours)", ours_desc, ours_test["confusion_matrix"],
                "results/test/final_metrics_test.json"),
        with_cm("N_final_v3_ensemble", "exp/segnext-fusion", seg_desc, seg_test["confusion_matrix"],
                f"{SEG_COMMIT}:{SEG_DIR}test/metrics.json"),
    ]
    for split in (val, test):  # every pooled entry must score the same ground-truth pixels
        gts = {tuple(e["cm"].sum(1).astype(np.int64)) for e in split if e["cm"] is not None}
        assert len(gts) == 1, gts
    return val, test


# --- figures ------------------------------------------------------------------------------

def bar_panel(ax, entries, title):
    n = len(CLASSES)
    width, gap = 0.19, 0.012
    x = np.arange(len(entries))
    for c in range(n):
        offs = (c - (n - 1) / 2) * width
        ax.bar(x + offs, [e["iou"][c] for e in entries], width - gap, color=SERIES[c], label=CLASSES[c],
               zorder=2, linewidth=0)
    half = n / 2 * width
    for i, e in enumerate(entries):
        m = e["mIoU"]
        ax.hlines(m, i - half - 0.03, i + half + 0.03, color=INK, linewidth=1.6, zorder=3)
        top = max(e["iou"]) + 0.035
        star = "*" if e["name"] == "uc2" else ""
        ax.text(i, top, f"mIoU {m:.3f}{star}", ha="center", va="bottom", fontsize=9.5,
                fontweight="bold", color=INK)
    labels = []
    for e in entries:
        labels.append(f"$\\bf{{{e['name'].replace('_', chr(92) + '_')}}}$\n{e['branch']}\n{e['desc']}")
    ax.set_xticks(x, labels, fontsize=8)
    ax.tick_params(axis="x", length=0, pad=6)
    for lbl, e in zip(ax.get_xticklabels(), entries):
        lbl.set_color(INK if "ours" in e["branch"] else INK2)
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlim(-0.6, len(entries) - 0.4)


def plot_iou(val, test, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [6, 2.3], "wspace": 0.08},
                               sharey=True)
    bar_panel(a, val, "Validation (46 ROIs, 29 patients)")
    bar_panel(b, test, "Test (43 ROIs, 29 patients)")
    a.set_ylabel("IoU (pooled over the split)")
    h, l = a.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK, linewidth=1.6))
    l.append("mIoU (mean of the 4 classes)")
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 0.985), ncol=5, frameon=False, fontsize=9,
               handlelength=1.4, columnspacing=1.6)
    fig.suptitle("Best entry of each branch: per-class IoU and mIoU", x=0.06, y=1.045, ha="left",
                 fontsize=12, fontweight="bold")
    notes = ("ens_w4 and N_final_v3_ensemble are recomputed from their saved confusion matrices. "
             "The b-branch entries are single models without TTA, copied from their README tables "
             "(best.pt, plain predictions, scripts/evaluate.py).\n"
             "b2_m13_samp_hed: Other IoU derived from its mIoU and the other three classes (rounding ±0.005).   "
             "* uc2: training-log stable IoU (mean of the last 6 epochs); its best-epoch mIoU is 0.473.   "
             "Only ens_w4 and N_final_v3_ensemble have Test scores.")
    fig.text(0.06, -0.075, notes, fontsize=7.8, color=INK2, ha="left", va="top", linespacing=1.5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def cm_panel(ax, e, split):
    cm = e["cm"]
    rows = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(rows, cmap=CMAP, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            v = rows[i, j]
            ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center", fontsize=9.5,
                    fontweight="bold" if i == j else "normal", color=SURFACE if v > 0.6 else INK)
    ax.set_xticks(range(4), CLASSES, fontsize=8.5)
    ax.set_yticks(range(4), CLASSES, fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(f"{e['name']}  ·  {e['branch']}\n{split}  ·  mIoU {e['mIoU']:.3f}", fontsize=10, pad=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground-truth class")
    return im


def plot_cm(val, test, path):
    cols = [e for e in val if e["cm"] is not None]
    fig, axes = plt.subplots(2, len(cols), figsize=(4.6 * len(cols) + 1.0, 9.4),
                             gridspec_kw={"hspace": 0.42, "wspace": 0.42})
    for j, e in enumerate(cols):
        im = cm_panel(axes[0, j], e, "Validation")
    for j, e in enumerate(test):
        cm_panel(axes[1, j], e, "Test")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03)
    cb.set_label("Share of the ground-truth row", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    fig.suptitle("Confusion matrices (rows sum to 100%; the diagonal is each class's recall)", x=0.08, y=0.975,
                 ha="left", fontsize=12, fontweight="bold")
    fig.text(0.08, 0.035, "The b branches (exp/b3-mods-v2, exp/b3, b2-experiments, b1-experiments) pushed no "
             "confusion matrix or predictions, so they have none here.", fontsize=7.8, color=INK2, ha="left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_csv(val, test, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "entry", "branch", "IoU_Other", "IoU_Invasive", "IoU_InSitu", "IoU_NormalGland",
                    "mIoU", "has_confusion_matrix", "source", "note"])
        for split, entries in (("validation", val), ("test", test)):
            for e in entries:
                w.writerow([split, e["name"], e["branch"], *[f"{v:.4f}" for v in e["iou"]], f"{e['mIoU']:.4f}",
                            "yes" if e["cm"] is not None else "no", e["source"], e["note"]])


def main():
    val, test = load()
    Path("docs/figures").mkdir(parents=True, exist_ok=True)
    plot_iou(val, test, "docs/figures/branches_iou.png")
    plot_cm(val, test, "docs/figures/branches_confusion.png")
    write_csv(val, test, "results/branches/branch_best_iou.csv")
    for split, entries in (("Validation", val), ("Test", test)):
        print(f"== {split}")
        for e in entries:
            print(f"  {e['name']:20s} {e['branch']:20s} " + " ".join(f"{v:.3f}" for v in e["iou"])
                  + f"  mIoU {e['mIoU']:.4f}")


if __name__ == "__main__":
    main()
