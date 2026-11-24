"""Exploratory analysis of the TIGER 4-class student dataset.

Usage:
    python scripts/analyze_dataset.py --data data/TIGER_4class_student --out docs

Writes:
    <out>/dataset_stats.json   summary numbers
    <out>/figures/*.png        figures used in README, dev notes, and the report
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

SPLITS = ["train", "validation", "test"]
SPLIT_LABEL = {"train": "Train", "validation": "Validation", "test": "Test"}
CLASSES = [0, 1, 2, 3]
CLASS_NAME = {0: "Other", 1: "Invasive tumor", 2: "In situ", 3: "Normal gland"}
# Course convention: gray=other, red=invasive, blue=in situ, green=normal.
CLASS_COLOR = {0: "#a8a6a0", 1: "#e34948", 2: "#2a78d6", 3: "#008300"}
SOURCE_COLOR = {"TCGA": "#2a78d6", "RUMC": "#eb6834", "JB": "#1baf7a"}

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK2,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
})


# --------------------------------------------------------------------------
# Per-patch scan
# --------------------------------------------------------------------------
def scan_patch(args):
    root, row = args
    img = np.asarray(Image.open(root / row["image_path"]).convert("RGB"))
    mask = np.asarray(Image.open(root / row["mask_path"]))
    valid = np.asarray(Image.open(root / row["valid_mask_path"]))
    uniq = np.unique(mask)
    counts = [int((mask == c).sum()) for c in CLASSES]
    vm = valid == 1
    consistent = bool(np.array_equal(vm, mask != 255))
    if vm.any():
        px = img[vm].astype(np.float64)
        mean_rgb = px.mean(0).tolist()
        # Optical density (Beer-Lambert), used for stain analysis.
        od = -np.log((px + 1.0) / 256.0)
        mean_od = od.mean(0).tolist()
        # Fraction of near-white background inside valid area.
        white = float((px.min(1) > 220).mean())
    else:
        mean_rgb = [np.nan] * 3
        mean_od = [np.nan] * 3
        white = np.nan
    return {
        "patch_id": row["patch_id"],
        "shape_ok": img.shape == (512, 512, 3) and mask.shape == (512, 512) and valid.shape == (512, 512),
        "mask_dtype": str(mask.dtype),
        "values_ok": bool(set(uniq.tolist()) <= {0, 1, 2, 3, 255}),
        "valid_values_ok": bool(set(np.unique(valid).tolist()) <= {0, 1}),
        "valid_consistent": consistent,
        "scan_c0": counts[0], "scan_c1": counts[1], "scan_c2": counts[2], "scan_c3": counts[3],
        "scan_valid": int(vm.sum()),
        "mean_r": mean_rgb[0], "mean_g": mean_rgb[1], "mean_b": mean_rgb[2],
        "od_r": mean_od[0], "od_g": mean_od[1], "od_b": mean_od[2],
        "white_frac": white,
    }


def scan_all(root, pm, workers):
    rows = [(root, r) for r in pm.to_dict("records")]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(scan_patch, rows, chunksize=32))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_class_share(stats, out):
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.grid(axis="y", visible=False)
    labels = [SPLIT_LABEL[s] for s in SPLITS] + ["All"]
    keys = SPLITS + ["all"]
    for i, k in enumerate(keys):
        left = 0.0
        for c in CLASSES:
            share = stats["pixel_share"][k][str(c)]
            ax.barh(i, share, left=left, color=CLASS_COLOR[c], height=0.62,
                    edgecolor="white", linewidth=2)
            if share > 0.04:
                ax.text(left + share / 2, i, f"{share * 100:.1f}%", ha="center", va="center",
                        color="white" if c != 0 else INK, fontsize=8)
            left += share
        small = "   ".join(f"{CLASS_NAME[c]} {stats['pixel_share'][k][str(c)] * 100:.1f}%" for c in [2, 3])
        ax.text(1.01, i, small, ha="left", va="center", fontsize=8, color=INK2, clip_on=False)
    ax.set_yticks(range(len(keys)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of valid pixels")
    ax.set_title("Class pixel share per split")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[c]) for c in CLASSES]
    ax.legend(handles, [f"{c} {CLASS_NAME[c]}" for c in CLASSES], ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.savefig(out / "class_pixel_share.png")
    plt.close(fig)


def fig_patch_presence(stats, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, c in zip(axes, CLASSES):
        vals = [stats["patch_presence"][s][str(c)] for s in SPLITS]
        x = np.arange(3)
        ax.bar(x, vals, color=CLASS_COLOR[c], width=0.6, edgecolor="white", linewidth=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(x, ["Train", "Val", "Test"])
        ax.set_title(f"{c} {CLASS_NAME[c]}", fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.12)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Patches containing class")
    fig.suptitle("How often each class appears in a patch", fontsize=10, fontweight="bold", color=INK, y=1.04)
    fig.savefig(out / "patch_class_presence.png")
    plt.close(fig)


def fig_cooccurrence(pm, out):
    present = np.stack([(pm[f"class_{c}_pixels"] > 0).values for c in CLASSES], 1).astype(int)
    co = present.T @ present
    diag = np.diag(co).astype(float)
    cond = co / diag[:, None]  # P(col present | row present)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.grid(False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
    im = ax.imshow(cond, cmap=cmap, vmin=0, vmax=1)
    names = [CLASS_NAME[c] for c in CLASSES]
    ax.set_xticks(range(4), names, rotation=30, ha="right")
    ax.set_yticks(range(4), names)
    for i in range(4):
        for j in range(4):
            v = cond[i, j]
            ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else INK)
    ax.set_xlabel("...also contains")
    ax.set_ylabel("Patches containing")
    ax.set_title("Class co-occurrence within patches")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.savefig(out / "class_cooccurrence.png")
    plt.close(fig)


def fig_sources(rm, pm, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    sources = [s for s in ["TCGA", "RUMC", "JB"] if s in set(rm["source"])]
    ax = axes[0]
    ax.grid(axis="y", visible=False)
    for i, sp in enumerate(SPLITS):
        sub = rm[rm.split == sp]
        left = 0
        for src in sources:
            n = int((sub.source == src).sum())
            ax.barh(i, n, left=left, color=SOURCE_COLOR[src], height=0.6, edgecolor="white", linewidth=2)
            if n >= 14:
                ax.text(left + n / 2, i, str(n), ha="center", va="center", color="white", fontsize=8)
            left += n
    ax.set_yticks(range(3), [SPLIT_LABEL[s] for s in SPLITS])
    ax.invert_yaxis()
    ax.set_xlabel("Number of ROIs")
    ax.set_title("ROIs by source and split")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SOURCE_COLOR[s]) for s in sources]
    ax.legend(handles, sources, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42))

    ax = axes[1]
    ax.grid(axis="y", visible=False)
    for i, src in enumerate(sources):
        sub = pm[pm.source == src]
        tot = sub[[f"class_{c}_pixels" for c in CLASSES]].sum().sum()
        left = 0
        for c in CLASSES:
            share = sub[f"class_{c}_pixels"].sum() / tot
            ax.barh(i, share, left=left, color=CLASS_COLOR[c], height=0.6, edgecolor="white", linewidth=2)
            if share > 0.06:
                ax.text(left + share / 2, i, f"{share * 100:.0f}%", ha="center", va="center",
                        color="white" if c != 0 else INK, fontsize=8)
            left += share
    ax.set_yticks(range(len(sources)), sources)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Class pixel share by source")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[c]) for c in CLASSES]
    ax.legend(handles, [CLASS_NAME[c] for c in CLASSES], ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(out / "sources.png")
    plt.close(fig)


def fig_roi_geometry(rm, pm, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axes[0]
    ax.scatter(rm.width, rm.height, s=12, color="#2a78d6", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("ROI width (px)")
    ax.set_ylabel("ROI height (px)")
    ax.set_title("ROI size")

    ax = axes[1]
    per_roi = pm.groupby("roi_id").size()
    ax.hist(per_roi, bins=30, color="#2a78d6", edgecolor="white", linewidth=1)
    ax.set_xlabel("Patches per ROI")
    ax.set_ylabel("ROIs")
    ax.set_title("Patches per ROI")
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    vf = pm.valid_pixels / (512 * 512)
    ax.hist(vf, bins=np.linspace(0, 1, 21), color="#2a78d6", edgecolor="white", linewidth=1)
    ax.set_xlabel("Valid pixel fraction")
    ax.set_ylabel("Patches")
    ax.set_title("Valid area per patch")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "roi_geometry.png")
    plt.close(fig)


def fig_stain(df, out):
    sources = [s for s in ["TCGA", "RUMC", "JB"] if s in set(df["source"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for src in sources:
        sub = df[df.source == src].dropna(subset=["od_r"])
        ax.scatter(sub.od_r, sub.od_b, s=4, alpha=0.45, color=SOURCE_COLOR[src], label=src, linewidths=0)
    ax.set_xlabel("Mean optical density, red channel")
    ax.set_ylabel("Mean optical density, blue channel")
    ax.set_title("Patch color by source")
    leg = ax.legend(markerscale=3, loc="upper left")
    for h in leg.legend_handles:
        h.set_alpha(1)

    ax = axes[1]
    data = [df[df.source == s].od_r.dropna().values + df[df.source == s].od_g.dropna().values
            + df[df.source == s].od_b.dropna().values for s in sources]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.2})
    for patch, s in zip(bp["boxes"], sources):
        patch.set_facecolor(SOURCE_COLOR[s])
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, len(sources) + 1), sources)
    ax.set_ylabel("Total mean optical density")
    ax.set_title("Staining intensity by source")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "stain_by_source.png")
    plt.close(fig)


def colorize(mask):
    rgb = np.full(mask.shape + (3,), 255, np.uint8)
    for c in CLASSES:
        rgb[mask == c] = np.array(matplotlib.colors.to_rgb(CLASS_COLOR[c])) * 255
    rgb[mask == 255] = (40, 40, 40)
    return rgb


def overlay(img, mask, alpha=0.45):
    col = colorize(mask).astype(float)
    out = img.astype(float).copy()
    m = (mask != 255) & (mask != 0)
    out[m] = (1 - alpha) * out[m] + alpha * col[m]
    out[mask == 255] = out[mask == 255] * 0.35
    return out.astype(np.uint8)


def load_small(path, max_side=900, nearest=False):
    im = Image.open(path)
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))),
                       Image.NEAREST if nearest else Image.BILINEAR)
    return np.asarray(im)


def fig_roi_examples(root, rm, out):
    # One train ROI rich in each tumor/gland class, chosen by share of valid pixels.
    tr = rm[rm.split == "train"].copy()
    picks = []
    for c in [1, 2, 3]:
        tr[f"s{c}"] = tr[f"class_{c}_pixels"] / tr.valid_pixels
        cand = tr[~tr.roi_id.isin(picks)].sort_values(f"s{c}", ascending=False)
        # Prefer a moderately sized ROI so the figure stays legible.
        cand = cand[(cand.width < 4000) & (cand.height < 4000)]
        picks.append(cand.iloc[0].roi_id)
    # Plus one irregular ROI (large ignore area) with several classes.
    mixed = tr[~tr.roi_id.isin(picks)].copy()
    mixed["n_cls"] = sum((mixed[f"class_{c}_pixels"] / mixed.valid_pixels > 0.01).astype(int) for c in CLASSES)
    mixed["vfrac"] = mixed.valid_pixels / (mixed.width * mixed.height)
    aspect = mixed.width / mixed.height
    mixed = mixed[(mixed.width < 4000) & (mixed.height < 4000) & (mixed.vfrac < 0.8) & aspect.between(0.7, 1.45)]
    picks.append(mixed.sort_values(["n_cls", "vfrac"], ascending=[False, True]).iloc[0].roi_id)

    fig, axes = plt.subplots(len(picks), 3, figsize=(7.2, 2.3 * len(picks)))
    for r, rid in enumerate(picks):
        row = rm[rm.roi_id == rid].iloc[0]
        img = load_small(root / row.image_path)[..., :3]
        mask = load_small(root / row.mask_path, nearest=True)
        shares = ", ".join(f"{CLASS_NAME[c]} {row[f'class_{c}_pixels'] / row.valid_pixels * 100:.0f}%"
                           for c in CLASSES if row[f"class_{c}_pixels"] / row.valid_pixels >= 0.005)
        for j, (title, im) in enumerate([("Image", img), ("Label", colorize(mask)),
                                         ("Overlay", overlay(img, mask))]):
            ax = axes[r, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title)
        axes[r, 0].set_ylabel(f"{rid} ({row.source})\n{row.width}x{row.height}", fontsize=8, color=INK2)
        axes[r, 1].set_xlabel(shares, fontsize=7, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[c]) for c in CLASSES]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#282828"))
    fig.legend(handles, [f"{c} {CLASS_NAME[c]}" for c in CLASSES] + ["255 Ignore"], ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "roi_examples.png")
    plt.close(fig)
    return picks


def fig_patch_examples(root, pm, out, n=4, seed=0):
    rng = np.random.default_rng(seed)
    tr = pm[(pm.split == "train") & (pm.valid_pixels > 0.9 * 512 * 512)]
    fig, axes = plt.subplots(4, n, figsize=(7.2, 7.4))
    for r, c in enumerate(CLASSES):
        share = tr[f"class_{c}_pixels"] / tr.valid_pixels
        cand = tr[share > 0.7]
        idx = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        for j, k in enumerate(idx):
            row = cand.iloc[k]
            img = np.asarray(Image.open(root / row.image_path).convert("RGB"))
            ax = axes[r, j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_edgecolor(CLASS_COLOR[c])
                s.set_linewidth(3)
                s.set_visible(True)
        axes[r, 0].set_ylabel(f"{c} {CLASS_NAME[c]}", fontsize=9, color=INK)
    fig.suptitle("Training patches where one class covers >70% of valid pixels",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "patch_examples.png")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/TIGER_4class_student"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = args.data.resolve()
    figs = args.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    pm = pd.read_csv(root / "patch_manifest.csv", encoding="utf-8-sig")
    rm = pd.read_csv(root / "roi_manifest.csv", encoding="utf-8-sig")
    stats = {}

    # ---- Integrity checks ------------------------------------------------
    checks = {}
    for sp in SPLITS:
        ids = (root / f"{sp}_patch_ids.txt").read_text().split()
        rids = (root / f"{sp}_roi_ids.txt").read_text().split()
        checks[f"{sp}_patch_ids_match_manifest"] = set(ids) == set(pm[pm.split == sp].patch_id)
        checks[f"{sp}_roi_ids_match_manifest"] = set(rids) == set(rm[rm.split == sp].roi_id)
    pats = {sp: set(rm[rm.split == sp].patient_id) for sp in SPLITS}
    checks["patient_overlap_train_val"] = len(pats["train"] & pats["validation"])
    checks["patient_overlap_train_test"] = len(pats["train"] & pats["test"])
    checks["patient_overlap_val_test"] = len(pats["validation"] & pats["test"])
    # Grid cells with no valid pixel are not shipped as patches. Confirm that every
    # missing cell is fully invalid in the ROI valid mask (stitching must fill them with 255).
    expected = (np.ceil(rm.width / 512) * np.ceil(rm.height / 512)).astype(int)
    got = pm.groupby("roi_id").size().reindex(rm.roi_id).values
    short = rm[expected.values != got]
    have = set(zip(pm.roi_id, pm.x, pm.y))
    missing_all_invalid = True
    for row in short.itertuples():
        vm = np.asarray(Image.open(root / row.valid_mask_path))
        for y in range(0, row.height, 512):
            for x in range(0, row.width, 512):
                if (row.roi_id, x, y) not in have and vm[y:y + 512, x:x + 512].any():
                    missing_all_invalid = False
    checks["grid_cells_total"] = int(expected.sum())
    checks["grid_cells_without_patch"] = int(expected.sum() - got.sum())
    checks["rois_with_missing_cells"] = int(len(short))
    checks["missing_cells_are_fully_invalid"] = missing_all_invalid
    roi_sum = rm.set_index("roi_id")[[f"class_{c}_pixels" for c in CLASSES] + ["valid_pixels"]]
    patch_sum = pm.groupby("roi_id")[[f"class_{c}_pixels" for c in CLASSES] + ["valid_pixels"]].sum()
    checks["patch_pixel_counts_sum_to_roi"] = bool((roi_sum.sort_index() == patch_sum.sort_index()).all().all())

    print(f"Scanning {len(pm)} patches ...")
    scan = scan_all(root, pm, args.workers)
    df = pm.merge(scan, on="patch_id")
    checks["all_shapes_512"] = bool(df.shape_ok.all())
    checks["mask_dtypes"] = sorted(df.mask_dtype.unique().tolist())
    checks["mask_values_subset_0123_255"] = bool(df.values_ok.all())
    checks["valid_mask_values_subset_01"] = bool(df.valid_values_ok.all())
    checks["valid_mask_equals_mask_ne_255"] = bool(df.valid_consistent.all())
    checks["scanned_counts_match_manifest"] = bool(all(
        (df[f"scan_c{c}"] == df[f"class_{c}_pixels"]).all() for c in CLASSES)
        and (df.scan_valid == df.valid_pixels).all())
    stats["integrity"] = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in checks.items()}

    # ---- Split overview --------------------------------------------------
    ov = {}
    for sp in SPLITS + ["all"]:
        r = rm if sp == "all" else rm[rm.split == sp]
        p = pm if sp == "all" else pm[pm.split == sp]
        ov[sp] = {
            "patients": int(r.patient_id.nunique()),
            "rois": int(len(r)),
            "patches": int(len(p)),
            "valid_pixels": int(p.valid_pixels.sum()),
            "sources": {k: int(v) for k, v in r.source.value_counts().items()},
        }
    stats["overview"] = ov

    # ---- Class distribution ----------------------------------------------
    share, presence, roi_presence, counts = {}, {}, {}, {}
    for sp in SPLITS + ["all"]:
        p = pm if sp == "all" else pm[pm.split == sp]
        r = rm if sp == "all" else rm[rm.split == sp]
        tot = p.valid_pixels.sum()
        counts[sp] = {str(c): int(p[f"class_{c}_pixels"].sum()) for c in CLASSES}
        share[sp] = {str(c): float(p[f"class_{c}_pixels"].sum() / tot) for c in CLASSES}
        nonempty = p[p.valid_pixels > 0]
        presence[sp] = {str(c): float((nonempty[f"class_{c}_pixels"] > 0).mean()) for c in CLASSES}
        roi_presence[sp] = {str(c): int((r[f"class_{c}_pixels"] > 0).sum()) for c in CLASSES}
    stats["pixel_counts"] = counts
    stats["pixel_share"] = share
    stats["patch_presence"] = presence
    stats["roi_presence_count"] = roi_presence
    tr = share["train"]
    freq = np.array([tr[str(c)] for c in CLASSES])
    stats["suggested_class_weights"] = {
        "inverse_frequency_normalized": dict(zip(map(str, CLASSES), (1 / freq / (1 / freq).sum() * 4).round(3).tolist())),
        "median_frequency": dict(zip(map(str, CLASSES), (np.median(freq) / freq).round(3).tolist())),
    }

    # ---- Patch composition -----------------------------------------------
    vf = pm.valid_pixels / 512 ** 2
    n_cls = sum((pm[f"class_{c}_pixels"] > 0).astype(int) for c in CLASSES)
    only_other = (pm.valid_pixels > 0) & (n_cls == 1) & (pm.class_0_pixels > 0)
    stats["patch_composition"] = {
        "empty_valid_patches": int((pm.valid_pixels == 0).sum()),
        "fully_valid_patches": int((vf == 1).sum()),
        "padded_patches": int(((pm.pad_right > 0) | (pm.pad_bottom > 0)).sum()),
        "mean_valid_fraction": float(vf.mean()),
        "patches_with_n_classes": {str(k): int(v) for k, v in n_cls.value_counts().sort_index().items()},
        "patches_only_other": int(only_other.sum()),
        "patches_only_other_by_split": {sp: int((only_other & (pm.split == sp)).sum()) for sp in SPLITS},
    }

    # ---- ROI geometry / resolution ---------------------------------------
    stats["roi_geometry"] = {
        "width": rm.width.describe().round(1).to_dict(),
        "height": rm.height.describe().round(1).to_dict(),
        "patches_per_roi": pm.groupby("roi_id").size().describe().round(1).to_dict(),
        "mpp": rm.mpp_x.describe().round(4).to_dict(),
        "mpp_by_source": rm.groupby("source").mpp_x.agg(["min", "median", "max"]).round(4).to_dict("index"),
        "rois_per_patient": rm.groupby("patient_id").size().describe().round(2).to_dict(),
    }

    # ---- Source effects --------------------------------------------------
    src = {}
    for s, sub in pm.groupby("source"):
        tot = sub.valid_pixels.sum()
        src[s] = {
            "rois": int(rm[rm.source == s].shape[0]),
            "patches": int(len(sub)),
            "class_share": {str(c): float(sub[f"class_{c}_pixels"].sum() / tot) for c in CLASSES},
        }
    for s, sub in df.groupby("source"):
        src[s]["mean_od_rgb"] = [float(sub[k].mean()) for k in ["od_r", "od_g", "od_b"]]
        src[s]["mean_rgb"] = [float(sub[k].mean()) for k in ["mean_r", "mean_g", "mean_b"]]
        src[s]["white_fraction_mean"] = float(sub.white_frac.mean())
    stats["by_source"] = src

    # ---- Figures -----------------------------------------------------------
    fig_class_share(stats, figs)
    fig_patch_presence(stats, figs)
    fig_cooccurrence(pm, figs)
    fig_sources(rm, pm, figs)
    fig_roi_geometry(rm, pm, figs)
    fig_stain(df, figs)
    stats["roi_examples"] = fig_roi_examples(root, rm, figs)
    fig_patch_examples(root, pm, figs)

    (args.out / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(stats, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
