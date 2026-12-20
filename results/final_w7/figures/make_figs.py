"""Figures for ens_w7 (2026-12-20) = filtered ens_w6 whose two base members (UNI2-h, H-optimus-0) are inferred with
overlapping 512 px windows + a 0.75 scale pass (slide512ms) instead of per-patch D4 TTA.

Reads only inputs/ (metrics JSONs and stitched-ROI summary.csv copied from ~/final_w7 and outputs/final* on the GPU
machine), ../eval_*_vs_ens_w6.json (evaluate.py JSONs) and roi_figs/ (stitched ROI figures). Runs no model.
Test panels are drawn only if inputs/test/ens_w7_metrics.json exists (Test is run once, after the Validation pick).

    python make_figs.py            # writes 01-05 PNGs + numbers.json next to this file
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
D = lambda *p: os.path.join(HERE, "inputs", *p)

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "DejaVu Sans"],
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
CLASSES = ["Other", "Invasive", "In situ", "Normal gland"]
CLS_ZH = ["Other\n(其他)", "Invasive\n(浸潤癌)", "In situ\n(原位癌)", "Normal gland\n(正常腺體)"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#dc3c3d", "#f0a3a3", "#efefef", "#9dc8f7", "#1b64be"])

# one hue, light -> dark, in the order the model was built
MODELS = [("ens_w4", "ens_w4（12/12）", "#c4c4c4"),
          ("ens_w6", "ens_w6（12/19，In situ 融合 + 過濾器）", "#8fbff2"),
          ("ens_w7", "DualPFM-ISE（ens_w7，12/20，最終）", "#1d6fd1")]
FINAL = "ens_w7"
HAS_TEST = os.path.exists(D("test", "ens_w7_metrics.json"))
SPLITS = [("validation", "Validation")] + ([("test", "Test")] if HAS_TEST else [])
ALL_SPLITS = [("validation", "Validation"), ("test", "Test")]
met = {sp: {m: json.load(open(D(sp, f"{m}_metrics.json"))) for m, _, _ in MODELS if os.path.exists(D(sp, f"{m}_metrics.json"))}
       for sp, _ in ALL_SPLITS}


def load_summary(split):
    """Per-ROI rows keyed by roi_id: ens_w6 / ens_w4 / control from the 12/19 stitching, ens_w7 from ~/final_w7."""
    rows = {r["roi_id"]: dict(r) for r in csv.DictReader(open(D(split, "summary_w6.csv")))}
    if os.path.exists(D(split, "summary.csv")):
        for r in csv.DictReader(open(D(split, "summary.csv"))):
            for k, v in r.items():
                if k.startswith("ens_w7") or k.startswith("ens_w6"):
                    if k.startswith("ens_w6") and rows[r["roi_id"]][k] != v:
                        raise SystemExit(f"{split} {r['roi_id']} {k}: {v} != {rows[r['roi_id']][k]}")
                    rows[r["roi_id"]][k] = v
    return list(rows.values())


summ = {sp: load_summary(sp) for sp, _ in ALL_SPLITS}
EVAL = os.path.dirname(HERE)  # results/final_w7/eval_<split>_vs_ens_w6.json (scripts/evaluate.py)
evals = {sp: json.load(open(os.path.join(EVAL, f"eval_{sp}_vs_ens_w6.json")))
         for sp, _ in ALL_SPLITS if os.path.exists(os.path.join(EVAL, f"eval_{sp}_vs_ens_w6.json"))}
numbers = {"has_test": HAS_TEST}


def delta(split, key):
    d = evals[split]["deltas"]
    return next(iter(d.values()))[key]


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def roi_mean_ci(rows, col, n_boot=2000, seed=0):
    """Mean of per-ROI mIoU, with a 95% CI from resampling patients (all ROIs of a drawn patient)."""
    by = {}
    for r in rows:
        by.setdefault(r["patient_id"], []).append(float(r[col]))
    pats = list(by)
    rng = np.random.default_rng(seed)
    boots = [np.mean([v for p in rng.choice(pats, len(pats)) for v in by[p]]) for _ in range(n_boot)]
    allv = [float(r[col]) for r in rows]
    return float(np.mean(allv)), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def fmt_d(x):
    return f"{x['delta']:+.3f}（{x['ci95'][0]:+.3f} ~ {x['ci95'][1]:+.3f}）"


# ---------------------------------------------------------------- 1. IoU / mIoU
def fig_iou():
    keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "roi"]
    labels = ["mIoU\n(pooled)"] + CLS_ZH + ["每張 ROI\n平均 mIoU"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9.6), sharey=True)
    numbers["iou"] = {}
    x = np.arange(len(keys))
    w = 0.27
    for ax, (split, name) in zip(axes, ALL_SPLITS):
        numbers["iou"][split] = {}
        for off, (m, label, col) in zip((-w - 0.01, 0, w + 0.01), MODELS):
            if m not in met[split]:
                ax.text(off + len(keys) / 2 - 0.5, 0.55, "DualPFM-ISE 的 Test 尚未跑（只跑一次，等核准）",
                        ha="center", fontsize=12, color="#1d6fd1",
                        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#1d6fd1", lw=1))
                continue
            d = met[split][m]
            vals, ci = [], []
            for k in keys:
                if k == "roi":
                    v, c = roi_mean_ci(summ[split], f"{m}_mIoU")
                else:
                    v, c = d[k], d["bootstrap_95ci"][k]
                vals.append(v)
                ci.append(c)
            numbers["iou"][split][m] = {"values": dict(zip(keys, vals)), "ci95": dict(zip(keys, ci))}
            ax.bar(x + off, vals, w, color=col, label=label, zorder=2)
            ax.errorbar(x + off, vals, yerr=[[v - c[0] for v, c in zip(vals, ci)], [c[1] - v for v, c in zip(vals, ci)]],
                        fmt="none", ecolor="#555555", elinewidth=0.9, capsize=2.5, zorder=3)
            for xi, v, c in zip(x + off, vals, ci):
                fin = m == FINAL
                ax.text(xi, c[1] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2 if fin else 7.4,
                        color=TXT if fin else TXT2, fontweight="bold" if fin else "normal")
        for xv in (0.5, len(keys) - 1.5):
            ax.axvline(xv, color="#c8c8c8", linewidth=0.8)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("IoU")
        grid_y(ax)
        if FINAL in met[split]:
            f = met[split][FINAL]
            ax.set_title(f"{name}（29 位病人）　最終 DualPFM-ISE mIoU {f['mIoU']:.3f}；比 ens_w6 {f['mIoU'] - met[split]['ens_w6']['mIoU']:+.3f}，"
                         f"比 ens_w4 {f['mIoU'] - met[split]['ens_w4']['mIoU']:+.3f}", loc="left", fontsize=11.5, color=TXT)
        else:
            ax.set_title(f"{name}（29 位病人）　ens_w6 mIoU {met[split]['ens_w6']['mIoU']:.3f}（目前已量過 Test 的版本）",
                         loc="left", fontsize=11.5, color=TXT)
    axes[0].legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16))
    fig.suptitle("各類 IoU 與 mIoU：ens_w4 → ens_w6（In situ 融合 + 過濾器）→ DualPFM-ISE（主模型改用 512 px 重疊滑窗 + 0.75 尺度，最終）",
                 x=0.01, ha="left", fontsize=13, color=TXT, y=1.0)
    dv = {k: delta("validation", k) for k in ("mIoU", "IoU_3", "roi_mIoU")}
    tail = ""
    if HAS_TEST and "test" in evals:
        dt = {k: delta("test", k) for k in ("mIoU", "IoU_3", "roi_mIoU")}
        tail = f"；\nTest：mIoU {fmt_d(dt['mIoU'])}，Normal gland {fmt_d(dt['IoU_3'])}，每張 ROI 平均 {fmt_d(dt['roi_mIoU'])}（Test 只跑一次，量 Validation 選出的版本）"
    fig.text(0.01, -0.075,
             "誤差線 = 95% patient bootstrap CI（以病人為單位重抽）。pooled IoU 由整個 split 加總的混淆矩陣計算；"
             "「每張 ROI 平均 mIoU」是先算每張 ROI 的 mIoU 再平均（46 / 43 張 ROI）。\n"
             f"DualPFM-ISE − ens_w6（paired patient bootstrap）：Validation mIoU {fmt_d(dv['mIoU'])}，Normal gland {fmt_d(dv['IoU_3'])}，"
             f"每張 ROI 平均 {fmt_d(dv['roi_mIoU'])}{tail}。\n"
             "DualPFM-ISE 只改主模型的推論方式（訓練、權重、In situ 模型、過濾器都不變）。12 種推論組合只用 Validation 選；"
             "split-half（14 位病人選、另 15 位評分，20 次）+0.0043 ± 0.0114，15/20 次勝過 ens_w6。",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(h_pad=3.2)
    fig.savefig(os.path.join(HERE, "01_iou_miou_val_test.png"))
    plt.close(fig)


# ---------------------------------------------------------- 2. confusion matrix
def draw_cm(ax, cm, title):
    row = cm / cm.sum(1, keepdims=True)
    ax.imshow(row, cmap=SEQ, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            c = "white" if row[i, j] > 0.55 else TXT
            ax.text(j, i - 0.1, f"{row[i, j] * 100:.1f}%", ha="center", va="center",
                    fontsize=11, color=c, fontweight="bold" if i == j else "normal")
            px = f"{cm[i, j] / 1e6:.2f}M px" if cm[i, j] >= 1e4 else f"{cm[i, j] / 1e3:.1f}K px"
            ax.text(j, i + 0.2, px, ha="center", va="center", fontsize=7.5, color=c)
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), [f"{c}\n(GT {cm[i].sum() / 1e6:.1f}M)" for i, c in enumerate(CLASSES)])
    ax.set_xlabel("預測 (Prediction)")
    ax.set_ylabel("真實 (Ground truth)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11.5, color=TXT)
    return row


def fig_cm():
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(6 * len(SPLITS), 5.2), squeeze=False)
    numbers["confusion_matrix"] = {}
    for ax, (split, name) in zip(axes[0], SPLITS):
        d = met[split][FINAL]
        cm = np.array(d["confusion_matrix"], dtype=float)
        row = draw_cm(ax, cm, f"{name}　mIoU {d['mIoU']:.3f}　pixel acc {d['pixel_acc']:.3f}")
        numbers["confusion_matrix"][split] = {"pixels": cm.astype(int).tolist(), "row_normalised": row.round(4).tolist()}
    fig.suptitle("最終 DualPFM-ISE 混淆矩陣（每列 = 該真實類別的像素被預測成什麼，列總和 100%）",
                 x=0.01, ha="left", fontsize=12.5, color=TXT, y=1.0)
    parts = []
    for split, name in SPLITS:
        r = np.array(numbers["confusion_matrix"][split]["row_normalised"])
        cm = np.array(numbers["confusion_matrix"][split]["pixels"], float)
        parts.append(f"{name}：In situ recall {r[2, 2] * 100:.1f}%、In situ 判成 Invasive {r[2, 1] * 100:.1f}%、"
                     f"In situ precision {cm[2, 2] / cm[:, 2].sum() * 100:.1f}%、Normal gland 判成 Other {r[3, 0] * 100:.1f}%")
    note = "　".join(parts)
    if not HAS_TEST:
        note += "\nTest 的混淆矩陣等 DualPFM-ISE 的 Test（只跑一次）跑完才畫。"
    fig.text(0.01, -0.06, "對角線 = recall。" + note, fontsize=8.5, color=TXT2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "02_confusion_matrix.png"))
    plt.close(fig)


def fig_cm_change():
    """Pixels moved by the new inference: confusion matrix of ens_w7 minus that of ens_w6, in pixels."""
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(6 * len(SPLITS), 5.0), squeeze=False)
    numbers["cm_change_px"] = {}
    for ax, (split, name) in zip(axes[0], SPLITS):
        a = np.array(met[split]["ens_w7"]["confusion_matrix"], dtype=float)
        b = np.array(met[split]["ens_w6"]["confusion_matrix"], dtype=float)
        diff = a - b
        numbers["cm_change_px"][split] = diff.astype(int).tolist()
        lim = np.abs(diff).max()
        ax.imshow(diff, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
        for i in range(4):
            for j in range(4):
                v = diff[i, j]
                txt = "0" if v == 0 else (f"{v / 1e3:+.0f}K" if abs(v) >= 1e3 else f"{v:+.0f}")
                ax.text(j, i, txt, ha="center", va="center", fontsize=11, color="white" if abs(v) > lim * 0.6 else TXT,
                        fontweight="bold" if abs(v) >= 1e5 else "normal")
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("預測 (Prediction)")
        ax.set_ylabel("真實 (Ground truth)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        correct = np.trace(diff)
        ax.set_title(f"{name}　判對的像素 {correct / 1e3:+.0f}K", loc="left", fontsize=11.5, color=TXT)
    fig.suptitle("改用 512 滑窗 + 0.75 尺度搬動了哪些像素（DualPFM-ISE − ens_w6 的混淆矩陣，像素數；藍 = 增加、紅 = 減少）",
                 x=0.01, ha="left", fontsize=12.5, color=TXT, y=1.0)
    dv = np.array(numbers["cm_change_px"]["validation"])
    fig.text(0.01, -0.14 if HAS_TEST else -0.09,
             f"Validation：Other 判對 {dv[0, 0] / 1e3:+.0f}K（Other 判成 Invasive {dv[0, 1] / 1e3:+.0f}K），"
             f"Invasive 判成 Other {dv[1, 0] / 1e3:+.0f}K，Normal gland 判對 {dv[3, 3] / 1e3:+.0f}K（判成 Other {dv[3, 0] / 1e3:+.0f}K），"
             f"In situ 判對 {dv[2, 2] / 1e3:+.0f}K（Other 判成 In situ {dv[0, 2] / 1e3:+.0f}K）。\n"
             "最大的變化在 Other / Invasive 交界：主模型看到 patch 邊界外的組織（視窗重疊、在整張 ROI 上滑動）並多看一個縮小的尺度，"
             "少把間質判成 Invasive，但也多漏了一些 Invasive。\nNormal gland 像素少，多判對 22K 就讓它的 IoU +0.020。"
             "In situ 的比例仍由 In situ 模型決定，所以 In situ 幾乎不變。"
             + (lambda dt: f"\nTest：Other 判對 {dt[0, 0] / 1e3:+.0f}K（Other 判成 Invasive {dt[0, 1] / 1e3:+.0f}K），"
                           f"Invasive 判對 {dt[1, 1] / 1e3:+.0f}K，Normal gland 判對 {dt[3, 3] / 1e3:+.0f}K"
                           f"（判成 Other {dt[3, 0] / 1e3:+.0f}K），In situ 判對 {dt[2, 2] / 1e3:+.0f}K。")(
                 np.array(numbers["cm_change_px"]["test"])) if HAS_TEST else "",
             fontsize=8.5, color=TXT2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "03_confusion_matrix_change_vs_ens_w6.png"))
    plt.close(fig)


# --------------------------------------------------------- 4-5. inference
def panels(img, n=6):
    """Column ranges of the n panels of a stitched ROI figure (image, GT, ens_w7, ens_w6, control, errors of
    ens_w7), placed from the full-width prediction panels and their pitch, and the plot rows."""
    a = np.asarray(img.convert("RGB")).astype(int)
    h = a.shape[0]
    band = a[int(h * 0.3):int(h * 0.7)]
    bg = np.array([250, 249, 245])
    nonbg = (np.abs(band - bg).sum(2) > 18).mean(0) > 0.5
    segs, start = [], None
    for x, f in enumerate(nonbg):
        if f and start is None:
            start = x
        if not f and start is not None:
            if x - start > 50:
                segs.append((start, x))
            start = None
    if start is not None:
        segs.append((start, len(nonbg)))
    wmax = max(e - s for s, e in segs)
    full = [s for s, e in segs if e - s >= wmax - 3]
    pitch = int(np.median(np.diff(full)))
    k0 = round(full[0] / pitch)
    starts = [full[0] + (k - k0) * pitch for k in range(n)]
    out = [(s, s + wmax) for s in starts]
    rows = np.where((np.abs(a[:, full[0]:full[0] + wmax] - bg).sum(2) > 18).mean(1) > 0.97)[0]
    return out, (rows.min(), rows.max() + 1)


GALLERY = {
    "validation": [
        ("roi_0173", "Normal gland 補得比較完整（Normal gland IoU 0.30 → 0.41）"),
        ("roi_0135", "Other / Invasive 交界較準（Invasive IoU 0.76 → 0.82）"),
        ("roi_0254", "Normal gland 與腫瘤邊界較準"),
        ("roi_0126", "大片 In situ 照樣判對（In situ 比例仍由 In situ 模型決定）"),
        ("roi_0134", "仍未解決：TCGA 的 In situ 整片判成 Invasive（In situ IoU 0）"),
        ("roi_0220", "代價：這張的 Invasive 少判了（Invasive IoU 0.28 → 0.15）"),
    ],
    # chosen after the single Test run, from inputs/test/summary.csv (largest changes both ways + typical cases)
    "test": [
        ("roi_0269", "Normal gland 補完整、patch 方格邊界消失（Normal gland IoU 0.57 → 0.74）"),
        ("roi_0085", "Normal gland 較準（0.82 → 0.88）"),
        ("roi_0201", "Other / Invasive 交界較準（Other IoU 0.76 → 0.79）"),
        ("roi_0236", "真的 In situ 照樣判對（In situ IoU 0.71）"),
        ("roi_0075", "仍未解決：大片 In situ 多半判成 Invasive 或 Other（In situ IoU 0.22）"),
        ("roi_0261", "代價：多出一小點 Normal gland 偽陽性，該類以 IoU 0 計入這張的平均（0.325 → 0.238）"),
    ],
}


def fig_gallery(split, fname, title):
    rows_by = {r["roi_id"]: r for r in summ[split]}
    rois = GALLERY[split]
    n = len(rois)
    fig, axes = plt.subplots(n, 5, figsize=(16, 3.0 * n), gridspec_kw={"wspace": 0.04, "hspace": 0.42})
    H = 3.0 * n
    fig.subplots_adjust(top=1 - 1.2 / H, bottom=0.75 / H, left=0.015, right=0.985)
    heads = ["H&E 影像", "Ground truth", "DualPFM-ISE（最終）", "ens_w6（12/19）", "DualPFM-ISE 的錯誤像素（洋紅）"]
    numbers.setdefault("gallery", {})[split] = {}
    for r, (roi, note) in enumerate(rois):
        img = Image.open(os.path.join(HERE, "roi_figs", split, roi + ".jpg"))
        segs, (y0, y1) = panels(img)
        s = rows_by[roi]
        for c, si in enumerate([0, 1, 2, 3, 5]):
            ax = axes[r, c]
            ax.imshow(img.crop((segs[si][0], y0, segs[si][1], y1)))
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(heads[c], fontsize=11.5, color=TXT, pad=30, fontweight="bold")
        f = lambda k: float(s[k])
        axes[r, 0].text(0, 1.04, f"{roi}（{s['source']}）ROI mIoU：DualPFM-ISE {f('ens_w7_mIoU'):.3f}　ens_w6 {f('ens_w6_mIoU'):.3f}"
                                 f"　—　{note}",
                        transform=axes[r, 0].transAxes, fontsize=10.5, color=TXT, va="bottom", clip_on=False)
        for c, m in ((2, "ens_w7"), (3, "ens_w6")):
            ious = " / ".join(f"{k} {float(s[f'{m}_IoU_{i}']):.2f}"
                              for i, k in enumerate(["Other", "Inv", "IS", "NG"]) if s[f"{m}_IoU_{i}"])
            axes[r, c].text(0, -0.02, "IoU：" + ious, transform=axes[r, c].transAxes, fontsize=8, color=TXT2, va="top")
        numbers["gallery"][split][roi] = {k: s[k] for k in s if k.startswith(("ens_w7", "ens_w6", "gt_share", "source"))}
    leg = [Patch(color=c, label=l) for c, l in [("#a5a5a0", "Other"), ("#e04a4a", "Invasive"),
                                                ("#2e7fd8", "In situ"), ("#1a8f1a", "Normal gland"),
                                                ("#222222", "Ignored (255)"), ("#ff00d4", "錯誤")]]
    fig.legend(handles=leg, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.05 / H))
    fig.suptitle(title, x=0.015, ha="left", va="top", fontsize=13.5, color=TXT, y=1 - 0.08 / H)
    fig.savefig(os.path.join(HERE, fname), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_iou()
    fig_cm()
    fig_cm_change()
    fig_gallery("validation", "04_validation_inference_gallery.png",
                "最終 DualPFM-ISE 在 Validation 的推論結果（整張 ROI，主模型以 512 px 重疊滑窗 + 0.75 尺度推論，拼回後再過濾 In situ；第 4 欄是 ens_w6）")
    if HAS_TEST and GALLERY["test"]:
        fig_gallery("test", "05_test_inference_gallery.png",
                    "最終 DualPFM-ISE 在 Test 的推論結果（整張 ROI；第 4 欄是 ens_w6）")
    json.dump(numbers, open(os.path.join(HERE, "numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("done", "with Test" if HAS_TEST else "Validation only")
