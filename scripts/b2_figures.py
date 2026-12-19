"""Figures and tables for the B2 (DeepLabV3+ R34) modification experiments, Validation only.

Reads only saved results and never runs a model:

    outputs/b2_*_sd*/summary.json, metrics_validation_plain.json, metrics_validation_tta.json
    outputs/b2_evaluation_validation.json       scripts/evaluate.py, best.pt, plain inference
    outputs/b2_rois_validation/                 scripts/stitch_rois.py (branch results-w4), seed 42

Writes:

    docs/figures/b2_cm_<config>.png             confusion matrix: row fractions and pixels per seed
    docs/figures/b2_cm_compact_<config>.png     compact confusion matrix, In situ -> Invasive outlined
    docs/figures/b2_source_<config>.png         mIoU and per-class IoU by source (JB / RUMC / TCGA)
    docs/figures/b2_roi_grid_val.jpg            eight Validation ROIs x six configs (seed 42)
    docs/figures/b2_roi_val_<roi>_<tag>.jpg     copies of stitch_rois.py figures for three ROIs
    docs/tracks/b2_deeplabv3plus_tables.md      all tables, with the figures embedded
    docs/tracks/b2_tables/*.csv                 one CSV per table
    docs/tracks/b2_tables/evaluation_validation.json   copy of outputs/b2_evaluation_validation.json

Conventions (docs/evaluation.md): every score is a fraction from 0 to 1 with 3 decimals, never a
percentage; each table says which weights it uses; seeds are reported as mean ± SD (sample SD);
rare-class claims carry their patient-bootstrap 95% CI. Mask colours are those of
scripts/stitch_rois.py and the docs figures.

Confusion matrices and source scores pool seeds 42-44: the matrices are summed, so every seed
weighs the same, and pixel counts are divided by 3 (pixels per seed). The mIoU in a header is the
mean of the three per-seed pooled mIoU values.

Usage (the stitching step needs scripts/stitch_rois.py from branch results-w4):

    git show origin/results-w4:scripts/stitch_rois.py > /tmp/stitch_rois.py
    PYTHONPATH=. python /tmp/stitch_rois.py --split validation --out outputs/b2_rois_validation \\
        --panel 520 --pred b2_m3_hed_sd42=outputs/b2_m3_hed_sd42/pred_validation_plain \\
        --pred b2_base_sd42=outputs/b2_base_sd42/pred_validation_plain ...   (six configs, M3 first)
    python scripts/b2_figures.py
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import class_scores, nanmean, stitch  # noqa: E402

DATA = ROOT / "data" / "TIGER_4class_student"
OUT = ROOT / "outputs"
ROIS_DIR = OUT / "b2_rois_validation"
FIG = ROOT / "docs" / "figures"
TRACKS = ROOT / "docs" / "tracks"
TAB_MD = TRACKS / "b2_deeplabv3plus_tables.md"
TAB_CSV = TRACKS / "b2_tables"

SEEDS = [42, 43, 44]
SHOW_SEED = 42
IGNORE = 255
CLASSES = ["Other", "Invasive", "In situ", "Normal gland"]
SHORT = ["Other", "Invasive", "In situ", "Normal"]
SOURCES = ["JB", "RUMC", "TCGA"]
THRESH_3SEED = 0.0134
THRESH_SCREEN = 0.0164

# config -> (label, change). These six have three seeds and saved predictions.
CONFIGS = {
    "b2_base": ("Base", "none"),
    "b2_m1_samp": ("M1 sampling", "M1 class-aware sampling"),
    "b2_m3_hed": ("M3 HED", "M3 HED + colour augmentation"),
    "b2_m2_dice": ("M2 CE+Dice", "M2 CE + Dice"),
    "b2_m13_samp_hed": ("M1+M3", "M1 + M3"),
    "b2_m13_dice": ("M1+M3+Dice", "M1 + M3 + M2 CE + Dice"),
}
SCREEN_ONLY = {
    "b2_m2_lovasz": ("M2 CE+Lovász", "M2 CE + Lovász"),
    "b2_m2_wce": ("M2 weighted CE", "M2 weighted CE"),
}
RECOMMENDED = "b2_m3_hed"

# The ROIs of the results-w4 grid; the three with a stitch_rois.py figure match docs/results.md §9.1.
GRID_ROIS = ["roi_0168", "roi_0260", "roi_0126", "roi_0153", "roi_0134", "roi_0221", "roi_0117", "roi_0192"]
ROI_FIGURES = {"roi_0126": "insitu", "roi_0134": "insitu_missed", "roi_0221": "normal"}

# scripts/stitch_rois.py colours ("same colours as the docs and deck figures").
MASK_RGB = {0: (166, 166, 160), 1: (224, 72, 72), 2: (42, 122, 216), 3: (0, 128, 0), IGNORE: (38, 38, 38)}
BACKGROUND = "#fbfaf7"
INK = "#1e1e1e"
MUTED = "#6e6e6e"
BLUES = LinearSegmentedColormap.from_list("b2_blues", ["#ffffff", "#dbe8f7", "#8fbbe8", "#3f86d6", "#0f4c9c"])
SOFT_BLUES = LinearSegmentedColormap.from_list("b2_soft", ["#f4f7fb", "#cfe0f5", "#5c9ce4"])


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 200, "text.color": INK,
                         "axes.unicode_minus": True})


# --- loading ----------------------------------------------------------------------------------

def load_json(path):
    with open(path) as f:
        return json.load(f)


def runs_of(cfg):
    return [f"{cfg}_sd{s}" for s in SEEDS if (OUT / f"{cfg}_sd{s}").is_dir()]


def summary(run):
    return load_json(OUT / run / "summary.json")


def plain(run):
    return load_json(OUT / run / "metrics_validation_plain.json")


# --- formatting -------------------------------------------------------------------------------

def f3(v):
    return "" if v is None or np.isnan(v) else f"{v:.3f}"


def mean_sd(vals):
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"


def signed(v):
    return f"{v:+.3f}".replace("-", "−")


def ci(lo_hi, sign=False):
    lo, hi = lo_hi
    if sign:
        return f"{signed(lo)} to {signed(hi)}"
    return f"{lo:.3f} to {hi:.3f}".replace("-", "−")


def fmt_px(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f}M px"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K px"
    return f"{n:.0f} px"


def text_on(value, threshold=0.55):
    return "white" if value >= threshold else INK


def strip_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --- figure: detailed confusion matrix ---------------------------------------------------------

def fig_confusion(cfg, cm_sum, miou, acc, n_seeds):
    label, change = CONFIGS[cfg]
    cm = cm_sum / n_seeds
    rows = cm.sum(1, keepdims=True)
    frac = cm / rows
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.imshow(frac, cmap=BLUES, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            v, c = frac[i, j], text_on(frac[i, j])
            ax.text(j, i - 0.1, f"{v:.3f}", ha="center", va="center", fontsize=13, color=c,
                    fontweight="bold" if i == j else "normal")
            ax.text(j, i + 0.2, fmt_px(cm[i, j]), ha="center", va="center", fontsize=8.5, color=c)
    ax.set_xticks(range(4), CLASSES, fontsize=10.5)
    ax.set_yticks(range(4), [f"{CLASSES[i]}\n(GT {rows[i, 0] / 1e6:.1f}M px)" for i in range(4)], fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Prediction", fontsize=11, color=MUTED)
    ax.set_ylabel("Ground truth", fontsize=11, color=MUTED)
    ax.set_title(f"Validation    mIoU {miou:.3f}    pixel acc {acc:.3f}", loc="left", fontsize=12.5, pad=10)
    fig.suptitle(f"B2 DeepLabV3+ R34 · {label}", x=0.02, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.012,
             f"Change: {change}. Seeds 42–44 pooled, best.pt, plain inference. Each row is a fraction of the\n"
             "true class and sums to 1; pixels per seed. mIoU and pixel acc (reference only): mean of the 3 seeds.",
             fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG / f"b2_cm_{cfg.removeprefix('b2_')}.png", facecolor="white")
    plt.close(fig)


# --- figure: compact confusion matrix ----------------------------------------------------------

def fig_confusion_compact(cfg, cm_sum):
    label, _ = CONFIGS[cfg]
    frac = cm_sum / cm_sum.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.set_xlim(-1.4, 4)
    ax.set_ylim(4.05, -0.85)
    ax.axis("off")
    gap = 0.06

    def cell(i, j, **kw):
        ax.add_patch(FancyBboxPatch((j + gap, i + gap), 1 - 2 * gap, 1 - 2 * gap,
                                    boxstyle="round,pad=0,rounding_size=0.08", **kw))

    for i in range(4):
        for j in range(4):
            cell(i, j, facecolor=SOFT_BLUES(min(frac[i, j] / 0.9, 1.0)), edgecolor="none")
            ax.text(j + 0.5, i + 0.5, f"{frac[i, j]:.3f}", ha="center", va="center", fontsize=11.5,
                    fontweight="bold" if i == j else "normal")
    cell(2, 1, facecolor="none", edgecolor=INK, linewidth=2)  # true In situ predicted Invasive
    for j in range(4):
        ax.text(j + 0.5, -0.3, SHORT[j], ha="center", va="center", fontsize=10.5, color=MUTED)
    for i in range(4):
        ax.text(-0.08, i + 0.5, CLASSES[i], ha="right", va="center", fontsize=10.5)
    ax.text(-0.08, -0.3, "True ↓  Pred →", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.text(2, -0.72, f"B2 DeepLabV3+ · {label}", ha="center", va="center", fontsize=12.5, fontweight="bold")
    fig.text(0.03, 0.02, "Bold = diagonal (correctly classified); outlined = true In situ predicted as Invasive.\n"
             "Fraction of each true class. Validation, seeds 42–44 pooled, best.pt, plain inference.",
             fontsize=7.3, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / f"b2_cm_compact_{cfg.removeprefix('b2_')}.png", facecolor="white")
    plt.close(fig)


# --- figure: scores by source ------------------------------------------------------------------

def fig_source(cfg, table, n_patients):
    label, _ = CONFIGS[cfg]
    cols = ["mIoU"] + SHORT
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=12, color=text_on(v),
                    fontweight="bold" if j == 0 else "normal")
    ax.set_xticks(range(len(cols)), cols, fontsize=10.5)
    ax.set_yticks(range(len(SOURCES)), [f"{s}\n({n_patients[s]} patients)" for s in SOURCES], fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(0.5, color="white", lw=3)
    ax.set_title("Validation, IoU by source", loc="left", fontsize=12, pad=8)
    fig.suptitle(f"B2 DeepLabV3+ R34 · {label}", x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.02, 0.02, "Mean of seeds 42–44, best.pt, plain inference. Colour scale fixed from 0 to 1 in every B2 figure.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / f"b2_source_{cfg.removeprefix('b2_')}.png", facecolor="white")
    plt.close(fig)


# --- figure: ROI grid --------------------------------------------------------------------------

def colorize(lab):
    out = np.empty(lab.shape + (3,), np.uint8)
    out[:] = MASK_RGB[IGNORE]
    for k in range(4):
        out[lab == k] = MASK_RGB[k]
    return out


def downsample(arr, max_side, is_mask):
    h, w = arr.shape[:2]
    s = max(1, int(np.ceil(max(h, w) / max_side)))
    if is_mask:
        return arr[::s, ::s]
    return np.asarray(Image.fromarray(arr).resize((w // s, h // s), Image.LANCZOS))


def legend_handles():
    hs = [Patch(facecolor=np.array(MASK_RGB[k]) / 255, edgecolor="#888", label=CLASSES[k]) for k in range(4)]
    hs.append(Patch(facecolor=np.array(MASK_RGB[IGNORE]) / 255, edgecolor="#888", label="Ignored (255)"))
    return hs


def shares_text(roi_row, top=3):
    px = np.array([roi_row[f"class_{k}_pixels"] for k in range(4)], dtype=float)
    frac = px / px.sum()
    return [f"{CLASSES[k]} {frac[k] * 100:.0f}%" for k in np.argsort(-frac)[:top] if frac[k] >= 0.01]


def fig_roi_grid(rois, roi_manifest, patches, roi_scores, seed_miou):
    """Stitched with src.evaluation.stitch (as stitch_rois.py); ROI mIoU from stitch_rois.py's summary.csv."""
    ncol = 2 + len(CONFIGS)
    fig, axes = plt.subplots(len(rois), ncol, figsize=(1.75 * ncol + 1.1, 1.9 * len(rois) + 0.9),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.32})
    fig.patch.set_facecolor(BACKGROUND)
    headers = ["Image", "Ground truth"] + [f"{lab}\nmIoU {seed_miou[c]:.3f}" for c, (lab, _) in CONFIGS.items()]
    for i, roi in enumerate(rois):
        r = roi_manifest.loc[roi]
        p = patches[patches.roi_id == roi]
        rows = list(zip(p.y, p.x, p.crop_height, p.crop_width))
        h, w = int(r.height), int(r.width)
        gt = np.asarray(Image.open(DATA / r.mask_path))
        img = np.asarray(Image.open(DATA / r.image_path).convert("RGB"))
        cells = [(downsample(img, 300, False), None), (downsample(colorize(gt), 300, True), None)]
        scores = {c: roi_scores.loc[roi, f"{c}_sd{SHOW_SEED}_mIoU"] for c in CONFIGS}
        best = max(scores.values())
        for cfg in CONFIGS:
            d = OUT / f"{cfg}_sd{SHOW_SEED}" / "pred_validation_plain"
            pred = stitch([np.asarray(Image.open(d / f"{pid}.png")) for pid in p.patch_id], rows, h, w)
            pred[gt == IGNORE] = IGNORE
            cells.append((downsample(colorize(pred), 300, True), scores[cfg]))
        for j, (arr, score) in enumerate(cells):
            ax = axes[i, j]
            ax.imshow(arr, interpolation="nearest")
            strip_axes(ax)
            if i == 0:
                ax.set_title(headers[j], fontsize=8.5, fontweight="bold")
            if score is not None:
                is_best = np.isclose(score, best)
                ax.text(0.5, -0.07, f"{score:.3f}", transform=ax.transAxes, ha="center", va="top", fontsize=8,
                        color=INK if is_best else MUTED, fontweight="bold" if is_best else "normal")
        label = "\n".join([roi, r.source] + shares_text(r))
        axes[i, 0].text(-0.08, 0.5, label, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=7.5)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=5,
               frameon=False, fontsize=8.5)
    fig.suptitle("B2 DeepLabV3+ R34 on Validation ROIs (seed 42)", fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.5, 0.003, f"Seed {SHOW_SEED}, best.pt, plain inference. Header: pooled Validation mIoU of the run. "
             "Under each panel: ROI mIoU (classes absent from truth and prediction left out); bold = best in the row.",
             ha="center", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.94, bottom=0.045)
    fig.savefig(FIG / "b2_roi_grid_val.jpg", facecolor=BACKGROUND, pil_kwargs={"quality": 90})
    plt.close(fig)


# --- tables ------------------------------------------------------------------------------------

def _numeric(cell):
    t = str(cell).replace("*", "").replace("−", "-").replace("+", "").split(" ")[0].split("/")[0]
    try:
        float(t)
        return True
    except ValueError:
        return False


class Tables:
    def __init__(self):
        self.parts = []

    def section(self, text):
        self.parts.append(text)

    def add(self, key, title, note, header, rows):
        TAB_CSV.mkdir(parents=True, exist_ok=True)
        with open(TAB_CSV / f"{key}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows([[str(c).replace("`", "").replace("**", "").replace("−", "-") for c in r] for r in rows])
        align = ["--:" if any(str(r[k]) for r in rows) and all(_numeric(r[k]) for r in rows if str(r[k]))
                 else "---" for k in range(len(header))]
        lines = [f"### {title}", "", note, "", f"CSV: [b2_tables/{key}.csv](b2_tables/{key}.csv)", "",
                 "| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        self.parts.append("\n".join(lines))

    def write(self, head):
        TAB_MD.write_text(head + "\n\n" + "\n\n".join(self.parts) + "\n", encoding="utf-8")


def main():
    setup_style()
    FIG.mkdir(parents=True, exist_ok=True)
    rois = pd.read_csv(DATA / "roi_manifest.csv", encoding="utf-8-sig")
    rois = rois[rois.split == "validation"].set_index("roi_id", drop=False)
    patches = pd.read_csv(DATA / "patch_manifest.csv", encoding="utf-8-sig")
    patches = patches[patches.split == "validation"]
    n_patients = rois.groupby("source").patient_id.nunique().to_dict()
    evaluation = load_json(OUT / "b2_evaluation_validation.json")
    ev = {Path(k).parent.name: v for k, v in evaluation["sources"].items()}
    deltas = {Path(k).parent.name: v for k, v in evaluation["deltas"].items()}
    roi_scores = pd.read_csv(ROIS_DIR / "summary.csv").set_index("roi_id")
    check = load_json(ROIS_DIR / "check.json")
    all_cfgs = {**CONFIGS, **SCREEN_ONLY}
    t = Tables()

    # --- decision tables (training-time scores) ---
    t.section("## Decision (training-time Validation scores)")
    rows = []
    for cfg, (label, _) in all_cfgs.items():
        for run in runs_of(cfg):
            s = summary(run)
            rows.append([f"`{run}`", label, run.rsplit("sd", 1)[1], s["best_epoch"], f3(s["stable_mIoU"]),
                         f3(s["best_mIoU"]), f3(s["last_mIoU"]), f"{s['train_minutes']:.1f}"])
    t.add("t1_runs", "Table 1. Every training run",
          "Weights: none chosen; this is the training log of each run. Stable = mean Validation mIoU over the last "
          "2 of 10 evaluations; best = best epoch; last = epoch 10.",
          ["Run", "Config", "Seed", "Best epoch", "Stable mIoU", "Best mIoU", "Last mIoU", "Train (min)"], rows)

    ref = np.mean([summary(r)["stable_mIoU"] for r in runs_of("b2_base")])
    ref42 = summary("b2_base_sd42")["stable_mIoU"]
    rows = []
    for cfg, (label, change) in all_cfgs.items():
        ss = [summary(r) for r in runs_of(cfg)]
        stable = [s["stable_mIoU"] for s in ss]
        if cfg == "b2_base":
            delta = counts = ""
        elif len(ss) >= 3:
            d = np.mean(stable) - ref
            delta, counts = signed(d), "Yes" if d >= THRESH_3SEED else "No"
        else:
            d = stable[0] - ref42
            delta, counts = f"{signed(d)} (screen)", "Yes" if d >= THRESH_SCREEN else "No"
        name = f"`{cfg}`" + (" (recommended)" if cfg == RECOMMENDED else "")
        rows.append([name, change, len(ss), mean_sd(stable), delta, counts]
                    + [f3(np.mean([s[f"stable_IoU_{c}"] for s in ss])) for c in range(4)])
    t.add("t2_decision", "Table 2. Decision on stable mIoU",
          "Weights: stable mIoU (last 2 of 10 evaluations), mean ± SD over seeds 42–44; per-class IoU is also the "
          f"stable value. Δ against the 3-seed mean of `b2_base` ({ref:.3f}); one-seed screens against `b2_base` "
          f"seed 42 ({ref42:.3f}). Counts when Δ ≥ {THRESH_3SEED} between 3-seed means or Δ ≥ {THRESH_SCREEN} for a "
          "screen ([evaluation.md](../evaluation.md#53-when-a-difference-counts), Section 5.3).",
          ["Config", "Change", "Seeds", "Stable mIoU", "Δ", "Counts?"] + [f"IoU {c}" for c in CLASSES], rows)

    # --- pooled scores of saved predictions ---
    t.section("## Pooled scores of the saved predictions (best.pt, plain inference)")
    pooled, seed_miou, src_rows, rows3, rows4, rows5 = {}, {}, [], [], [], []
    for cfg, (label, _) in CONFIGS.items():
        runs = runs_of(cfg)
        ms = [plain(r) for r in runs]
        cms = np.array([m["confusion_matrix"] for m in ms], dtype=np.float64)
        cm_sum = cms.sum(0)
        pooled[cfg] = cm_sum
        seed_miou[cfg] = plain(f"{cfg}_sd{SHOW_SEED}")["mIoU"]
        per = [class_scores(c) for c in cms]
        fig_confusion(cfg, cm_sum, np.mean([m["mIoU"] for m in ms]), np.mean([m["pixel_acc"] for m in ms]), len(runs))
        fig_confusion_compact(cfg, cm_sum)
        src = np.array([[np.mean([m["per_source"][s]["mIoU"] for m in ms])]
                        + [np.mean([m["per_source"][s][f"IoU_{c}"] for m in ms]) for c in range(4)] for s in SOURCES])
        fig_source(cfg, src, n_patients)

        rows3.append([label, mean_sd([m["mIoU"] for m in ms])] + [mean_sd([p["iou"][c] for p in per]) for c in range(4)]
                     + [mean_sd([m["mDice"] for m in ms]), mean_sd([m["pixel_acc"] for m in ms])])
        rows4.append([label] + [f"{np.mean([p['precision'][c] for p in per]):.3f} / "
                                f"{np.mean([p['recall'][c] for p in per]):.3f}" for c in range(4)])
        frac = cm_sum / cm_sum.sum(1, keepdims=True)
        rows5 += [[label, CLASSES[i]] + [f"{frac[i, j]:.3f}" for j in range(4)] for i in range(4)]
        src_rows += [[label, s, n_patients[s]] + [f3(v) for v in src[k]] for k, s in enumerate(SOURCES)]

    t.add("t3_pooled", "Table 3. Pooled Validation scores",
          "Weights: best Validation epoch (`best.pt`), plain inference; one confusion matrix per run over the "
          "split; mean ± SD over seeds 42–44. This is the scoring of the must-check table in "
          "[b2_deeplabv3plus.md](b2_deeplabv3plus.md). mDice and pixel accuracy are for reference only.",
          ["Config", "mIoU"] + [f"IoU {c}" for c in CLASSES] + ["mDice (ref.)", "Pixel acc (ref.)"], rows3)

    rows = []
    for cfg, (label, _) in CONFIGS.items():
        for s in SEEDS:
            run = f"{cfg}_sd{s}"
            e = ev[run]
            row = [label, s, f"{e['mIoU']:.3f} ({ci(e['ci95']['mIoU'])})",
                   f"{e['IoU_2']:.3f} ({ci(e['ci95']['IoU_2'])})", f"{e['IoU_3']:.3f} ({ci(e['ci95']['IoU_3'])})"]
            if cfg == "b2_base":
                row += ["", "", ""]
            else:
                d = deltas[run]
                row += [f"{signed(d[k]['delta'])} ({ci(d[k]['ci95'], sign=True)})" for k in ("mIoU", "IoU_2", "IoU_3")]
            rows.append(row)
    t.add("t4_ci", "Table 4. Per-seed scores with 95% CIs",
          "Weights: best.pt, plain inference. Patient-bootstrap 95% CI (1,000 resamples) of each score, and the "
          "paired patient-bootstrap 95% CI of the difference against the three `b2_base` seeds "
          "(`scripts/evaluate.py`). A difference is clear only when its CI excludes 0.",
          ["Config", "Seed", "mIoU (95% CI)", "IoU In situ (95% CI)", "IoU Normal gland (95% CI)",
           "Δ mIoU (95% CI)", "Δ IoU In situ (95% CI)", "Δ IoU Normal gland (95% CI)"], rows)
    t.add("t5_prec_rec", "Table 5. Precision / recall per class",
          "Weights: best.pt, plain inference; pooled per run, mean over seeds 42–44. Each cell is precision / recall.",
          ["Config"] + CLASSES, rows4)
    t.add("t6_confusion", "Table 6. Confusion matrices",
          "Weights: best.pt, plain inference; seeds 42–44 pooled. Each row is the fraction of the true class "
          "predicted as each class and sums to 1. Figures: `b2_cm_<config>.png`, `b2_cm_compact_<config>.png`.",
          ["Config", "Ground truth"] + [f"→ {c}" for c in CLASSES], rows5)
    t.add("t7_source", "Table 7. Scores by source",
          "Weights: best.pt, plain inference; mean of seeds 42–44. TCGA holds 67% of the Validation In situ "
          "pixels (4 patients). Figures: `b2_source_<config>.png`.",
          ["Config", "Source", "Patients", "mIoU"] + [f"IoU {c}" for c in CLASSES], src_rows)

    rows = []
    for cfg, (label, _) in CONFIGS.items():
        es = [ev[f"{cfg}_sd{s}"] for s in SEEDS]
        g = lambda f: mean_sd([f(e) for e in es])  # noqa: E731
        rows.append([label, g(lambda e: e["per_roi"]["mIoU"]), g(lambda e: e["per_roi"]["mIoU_worst10"]),
                     g(lambda e: e["per_patient"]["mIoU"]), g(lambda e: e["tumour_Dice"]),
                     g(lambda e: e["insitu_as_invasive"]), g(lambda e: e["regions"]["mBF"]),
                     g(lambda e: e["regions"]["lesion_F1_2"]), g(lambda e: e["regions"]["lesion_F1_3"]),
                     f"{np.mean([e['regions']['found_2'] for e in es]):.1f} of {es[0]['regions']['lesions_2']}",
                     f"{np.mean([e['regions']['found_3'] for e in es]):.1f} of {es[0]['regions']['lesions_3']}"])
    t.add("t8_complementary", "Table 8. Complementary metrics",
          "Weights: best.pt, plain inference; `scripts/evaluate.py`, mean ± SD over seeds 42–44. "
          "In situ→Invasive: fraction of In situ pixels predicted Invasive (lower is better). Lesions: regions "
          "of at least 1,000 px found (count).",
          ["Config", "Per-ROI mIoU", "Worst-10% ROI mIoU", "Per-patient mIoU", "Tumour Dice", "In situ→Invasive",
           "Boundary F1 (16 px)", "Lesion F1 In situ", "Lesion F1 Normal gland", "In situ lesions found",
           "Normal gland lesions found"], rows)

    rows = []
    for cfg, (label, _) in CONFIGS.items():
        for run in runs_of(cfg):
            tta = OUT / run / "metrics_validation_tta.json"
            if tta.exists():
                p, q = plain(run)["mIoU"], load_json(tta)["mIoU"]
                rows.append([f"`{run}`", label, f3(p), f3(q), signed(q - p)])
    t.add("t9_tta", "Table 9. TTA against plain inference",
          "Weights: best.pt. TTA = 8 flips and rotations. Only the runs scored with TTA; every change is within "
          f"±0.009, below the one-seed threshold {THRESH_SCREEN}, so TTA is not used.",
          ["Run", "Config", "mIoU plain", "mIoU TTA", "Δ"], rows)

    # --- ROIs ---
    t.section("## Whole ROIs (seed 42)")
    for roi, tag in ROI_FIGURES.items():
        shutil.copyfile(ROIS_DIR / "figures" / f"{roi}.jpg", FIG / f"b2_roi_val_{roi.removeprefix('roi_')}_{tag}.jpg")
    fig_roi_grid(GRID_ROIS, rois, patches, roi_scores, seed_miou)
    rows = []
    for roi in GRID_ROIS:
        r = rois.loc[roi]
        vals = [roi_scores.loc[roi, f"{c}_sd{SHOW_SEED}_mIoU"] for c in CONFIGS]
        best = max(vals)
        rows.append([roi, r.source, ", ".join(shares_text(r))]
                    + [f"**{v:.3f}**" if np.isclose(v, best) else f"{v:.3f}" for v in vals])
    mean_row = ["Mean of all 46 ROIs", "", ""] + [f3(roi_scores[f"{c}_sd{SHOW_SEED}_mIoU"].mean()) for c in CONFIGS]
    t.add("t10_rois", "Table 10. ROI mIoU on the example ROIs",
          f"Weights: seed {SHOW_SEED}, best.pt, plain inference. From `scripts/stitch_rois.py` (branch `results-w4`), "
          "which stitched all 46 Validation ROIs and matched the provided full-ROI masks in every one. ROI mIoU leaves "
          "out classes absent from both truth and prediction; its mean over ROIs is the per-ROI mIoU of "
          "`scripts/evaluate.py`. Bold = best in the row; ground truth shares are percentages of valid pixels. "
          "All 46 ROIs: `b2_tables/t10_rois_all.csv`.",
          ["ROI", "Source", "Ground truth"] + [lab for lab, _ in CONFIGS.values()], rows + [mean_row])
    shutil.copyfile(ROIS_DIR / "summary.csv", TAB_CSV / "t10_rois_all.csv")
    shutil.copyfile(OUT / "b2_evaluation_validation.json", TAB_CSV / "evaluation_validation.json")

    assert check["gt_equal_rois"] == check["rois"] == 46 and not check["problems"], "stitching check failed"

    fig_rows = "\n".join(
        f"| {lab} | [matrix](../figures/b2_cm_{c.removeprefix('b2_')}.png) | "
        f"[compact](../figures/b2_cm_compact_{c.removeprefix('b2_')}.png) | "
        f"[by source](../figures/b2_source_{c.removeprefix('b2_')}.png) |" for c, (lab, _) in CONFIGS.items())
    head = f"""# B2 modifications (DeepLabV3+ R34): figures and tables

Figures and full tables for [b2_deeplabv3plus.md](b2_deeplabv3plus.md), Validation only; B2 is not on the Test list,
so it has no Test score. Generated by `python scripts/b2_figures.py` from saved results only (no model was run).
Scores are fractions from 0 to 1 with 3 decimals ([evaluation.md](../evaluation.md), Section 8); every table says
which weights it uses. The `scripts/evaluate.py` output behind Tables 4 and 8 (six configs, seeds 42–44, against
the three `b2_base` seeds, `best.pt`, plain) is [b2_tables/evaluation_validation.json](b2_tables/evaluation_validation.json). Mask colours: grey Other, red Invasive, blue In situ, green Normal gland, black ignored (255).

## Figures

The recommended recipe, M3 (`b2_m3_hed`), seeds 42–44 pooled:

![B2 M3 confusion matrix](../figures/b2_cm_m3_hed.png)

![B2 M3 compact confusion matrix](../figures/b2_cm_compact_m3_hed.png)

![B2 M3 IoU by source](../figures/b2_source_m3_hed.png)

Every config:

| Config | Confusion matrix | Compact | By source |
|---|---|---|---|
{fig_rows}

Eight Validation ROIs, all six configs (seed 42):

![B2 Validation ROI grid](../figures/b2_roi_grid_val.jpg)

The three ROIs of `docs/results.md` Section 9.1 on branch `results-w4`, drawn by `scripts/stitch_rois.py`:
image, ground truth, the six configs (seed 42), and the pixels M3 gets wrong (magenta).

![roi_0126, RUMC, In situ](../figures/b2_roi_val_0126_insitu.jpg)

![roi_0134, TCGA, In situ predicted as Invasive](../figures/b2_roi_val_0134_insitu_missed.jpg)

![roi_0221, JB, Normal gland](../figures/b2_roi_val_0221_normal.jpg)

The predictions are made patch by patch (512 px, no overlap), so class changes along the patch grid show as straight
edges."""
    t.write(head)
    print(f"figures in {FIG.relative_to(ROOT)}: " + str(len(list(FIG.glob('b2_*')))))
    print(f"tables: {TAB_MD.relative_to(ROOT)}, {TAB_CSV.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
