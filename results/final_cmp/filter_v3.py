"""Does the In situ filter of ens_w6 carry over to another model? Kevin's v3 ensemble + the same filter.

Validation only (choosing). CPU, read-only on ~/k123/v3, outputs/final and the data; writes ~/final_cmp/filter_v3.{md,json}.
Run from the live repo root:  .venv/bin/python ~/final_cmp/filter_v3.py

v3 alone = argmax of its float16 probabilities (as K1). Filter (same rule as scripts/ensemble.py insitu_filter):
on each stitched ROI, In situ components smaller than A px, or whose mean In situ share is below t, are relabelled
to the best class other than In situ. The share is v3's own p(In situ) / (p(In situ) + p(Invasive)), because v3 has
no separate In situ models. Grid A x t; pooled mIoU decides, per-ROI mIoU and the In situ lesion metrics are reported.
Checks: ens_w6's setting as is (A = 2000, t = 0.8, tuned on ens_w6), the best option, and an honest pick
(chosen on half the patients, scored on the other half, 20 halves). Filtered ens_w6 is shown for reference.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src import evaluation as ev  # noqa: E402
from src.data import load_manifest  # noqa: E402
from src.infer import load_masks  # noqa: E402
import ensemble as E  # noqa: E402

F = Path.home() / "final_cmp"
K = Path.home() / "k123" / "v3"
CHUNK, N_BOOT, REPEATS = 32, 2000, 20
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
AREAS = (0, 1000, 2000, 5000, 10000, 20000, 50000)
SHARES = (0.0, 0.5, 0.6, 0.7, 0.8)
W6_SETTING = (2000, 0.8)

t0 = time.time()
log = lambda m: print(f"{m} | {time.time() - t0:.0f}s", flush=True)
split = "validation"
masks, ds = load_masks(E.DATA_ROOT, split)
ids = list(ds.ids)
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
man = load_manifest(str(E.DATA_ROOT)).set_index("patch_id").loc[ids].reset_index()
uniq = np.array(sorted(set(patients.tolist())))

# ---------------------------------------------------------------- v3 maps: pred, alt (best non-In situ), share
meta = json.loads((K / f"N_final_v3_ensemble_{split}_patch_ids.json").read_text())
assert meta["class_order"] == ["other", "invasive_tumor", "in_situ_carcinoma", "normal_glands"]
pos = {p: i for i, p in enumerate(meta["patch_ids"])}
assert set(pos) == set(ids) and len(pos) == len(ids)
v = np.load(K / meta["npy_file"], mmap_mode="r")
order = np.array([pos[p] for p in ids])
n = len(ids)
pred = np.empty((n, 512, 512), np.uint8)
alt = np.empty_like(pred)
share = np.empty_like(pred)
for i in range(0, n, CHUNK):
    p = np.stack([np.asarray(v[j]) for j in order[i:i + CHUNK]]).astype(np.float32)
    pred[i:i + CHUNK] = p.argmax(1)
    share[i:i + CHUNK] = np.round(np.clip(p[:, 2] / np.maximum(p[:, 1] + p[:, 2], 1e-6), 0, 1) * 255).astype(np.uint8)
    p[:, 2] = -1
    alt[i:i + CHUNK] = p.argmax(1)
log("v3 maps built")

# filtered ens_w6 (outputs/final PNGs), for reference only
w6 = np.stack([np.asarray(Image.open(ROOT / "outputs" / "final" / f"pred_{split}" / f"{i}.png")) for i in ids])

ROIS = []
for roi, rows_ in man.groupby("roi_id", sort=False):
    idx = rows_.index.to_numpy()
    ROIS.append((roi, idx, rows_[["y", "x", "crop_height", "crop_width"]].to_numpy(),
                 int(rows_["roi_height"].iloc[0]), int(rows_["roi_width"].iloc[0]), patients[idx[0]], sources[idx[0]]))
roi_pat = np.array([r[5] for r in ROIS])
roi_src = np.array([r[6] for r in ROIS])
roi_names = np.array([r[0] for r in ROIS])
GT = {r[0]: ev.stitch([masks[i] for i in r[1]], r[2], r[3], r[4], 255) for r in ROIS}
SRCS = sorted(set(sources.tolist()))


def cm4(g, p):
    return np.bincount(g.astype(np.int64) * 4 + p, minlength=16).reshape(4, 4)


def roi_cms_of(pm):
    out = np.zeros((len(ROIS), 4, 4), np.int64)
    for j, (roi, idx, boxes, h, w, _, _) in enumerate(ROIS):
        g, p = GT[roi], ev.stitch([pm[i] for i in idx], boxes, h, w, 255)
        valid = (g != 255) & (p != 255)
        out[j] = cm4(g[valid], p[valid].astype(np.int64))
    return out


def component_tables():
    tabs = []
    for roi, idx, boxes, h, w, _, _ in ROIS:
        g = GT[roi]
        p = ev.stitch([pred[i] for i in idx], boxes, h, w, 255)
        al = ev.stitch([alt[i] for i in idx], boxes, h, w, 255)
        sh = ev.stitch([share[i] for i in idx], boxes, h, w, 0)
        valid = (g != 255) & (p != 255)
        base = cm4(g[valid], p[valid].astype(np.int64))
        k, lab, stats, _ = cv2.connectedComponentsWithStats((p == 2).astype(np.uint8), connectivity=8)
        lv, gv, av = lab[valid], g[valid].astype(np.int64), al[valid].astype(np.int64)
        s = lv > 0
        ga = np.bincount(lv[s] * 16 + gv[s] * 4 + av[s], minlength=k * 16).reshape(k, 4, 4)
        g2 = np.bincount(lv[s] * 4 + gv[s], minlength=k * 4).reshape(k, 4)
        delta = ga.astype(np.int64)
        delta[:, :, 2] -= g2
        area = stats[:, cv2.CC_STAT_AREA]
        msh = np.bincount(lab.ravel(), weights=sh.ravel().astype(np.float64), minlength=k) / np.maximum(area, 1) / 255
        tabs.append((base, area[1:], msh[1:], delta[1:]))
    return tabs


def option_cms(tabs, amin, tmin):
    out = np.zeros((len(tabs), 4, 4), np.int64)
    for j, (base, area, msh, delta) in enumerate(tabs):
        drop = (area < amin) | (msh < tmin)
        out[j] = base + delta[drop].sum(0)
    return out


def filtered_canvas(roi, idx, boxes, h, w, amin, tmin):
    p = ev.stitch([pred[i] for i in idx], boxes, h, w, 255)
    if amin or tmin:
        al = ev.stitch([alt[i] for i in idx], boxes, h, w, 255)
        sh = ev.stitch([share[i] for i in idx], boxes, h, w, 0)
        k, lab, stats, _ = cv2.connectedComponentsWithStats((p == 2).astype(np.uint8), connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        msh = np.bincount(lab.ravel(), weights=sh.ravel().astype(np.float64), minlength=k) / np.maximum(area, 1) / 255
        drop = (area < amin) | (msh < tmin)
        drop[0] = False
        m = drop[lab]
        p[m] = al[m]
    return p


def region_panel(amin=None, tmin=None, pm=None):
    bnd, les = 0, 0
    for roi, idx, boxes, h, w, _, _ in ROIS:
        p = ev.stitch([pm[i] for i in idx], boxes, h, w, 255) if pm is not None else filtered_canvas(roi, idx, boxes, h, w, amin, tmin)
        b, l_ = ev.region_counts(p, GT[roi])
        bnd, les = bnd + b, les + l_
    return ev.summarize_regions(bnd, les)


def per_patient(cms):
    return np.stack([cms[roi_pat == p].sum(0) for p in uniq])


def summary(cms):
    cm = cms.sum(0)
    pnl = ev.panel_from_cm(cm)
    roi = ev.unit_scores(cms, roi_names)
    row = {"mIoU": pnl["mIoU"], "IoU": [pnl[f"IoU_{c}"] for c in range(4)], "roi_mIoU": roi["mIoU"],
           "roi_mIoU_worst10": roi["mIoU_worst10"], "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1))}
    for s in SRCS:
        ps = ev.panel_from_cm(cms[roi_src == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"] = ps["mIoU"], ps["IoU_2"]
    return row


roi_iou = lambda cms: np.array([ev.nanmean(ev.class_scores(m)["iou"]) for m in cms])
rois_of = [np.flatnonzero(roi_pat == p) for p in uniq]
roi_mean = lambda r, idx: ev.nanmean(r[np.concatenate([rois_of[i] for i in idx])])


def roi_ci(ra, rb):
    rng = np.random.default_rng(0)
    full = roi_mean(ra, np.arange(len(uniq))) - roi_mean(rb, np.arange(len(uniq)))
    d = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(uniq), len(uniq))
        d.append(roi_mean(ra, idx) - roi_mean(rb, idx))
    return {"delta": float(full), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def honest(score_fn, opts, base):
    """Pick the best option on half the patients, score it on the other half against base."""
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(REPEATS):
        perm = rng.permutation(len(uniq))
        ha, hb = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
        best = max(opts, key=lambda k: score_fn(k, ha))
        picks.append((best, score_fn(best, hb) - score_fn(base, hb)))
    g = np.array([x for _, x in picks])
    cnt = {}
    for p_, _ in picks:
        cnt[str(p_)] = cnt.get(str(p_), 0) + 1
    return {"picked": cnt, "gain_mean": float(g.mean()), "gain_sd": float(g.std(ddof=1)), "ahead": int((g > 0).sum()),
            "repeats": REPEATS}


# ---------------------------------------------------------------- grid
tabs = component_tables()
opts = {(a, t): option_cms(tabs, a, t) for a in AREAS for t in SHARES}
base = (0, 0.0)
v3_m = ev.panel_from_cm(opts[base].sum(0))["mIoU"]
log(f"v3 alone from stitched ROIs: {v3_m:.6f}")
assert abs(v3_m - 0.628398) < 5e-6, "v3 alone not reproduced"
w6_cms = roi_cms_of(w6)
w6_m = ev.panel_from_cm(w6_cms.sum(0))["mIoU"]
log(f"filtered ens_w6 from PNGs: {w6_m:.6f}")
assert abs(w6_m - 0.665153) < 5e-6, "filtered ens_w6 not reproduced"

table = {k: summary(c) for k, c in opts.items()}
rI = {k: roi_iou(c) for k, c in opts.items()}
perP = {k: per_patient(c) for k, c in opts.items()}
pooled_fn = lambda k, idx: ev.panel_from_cm(perP[k][idx].sum(0))["mIoU"]
h_pooled = honest(pooled_fn, list(opts), base)
h_roi = honest(lambda k, idx: roi_mean(rI[k], idx), list(opts), base)
best_pooled = max(opts, key=lambda k: table[k]["mIoU"])
best_roi = max(opts, key=lambda k: table[k]["roi_mIoU"])
show = list(dict.fromkeys([base, W6_SETTING, best_pooled, best_roi]))
name = lambda k: "v3 alone" if k == base else f"v3 + filter A={k[0]}, t={k[1]}"
detail = {}
for k in show:
    d = ev.paired_bootstrap(opts[k], [opts[base]], roi_pat, KEYS, n_boot=N_BOOT, seed=0) if k != base else None
    dw = ev.paired_bootstrap(opts[k], [w6_cms], roi_pat, KEYS, n_boot=N_BOOT, seed=0)
    rg = region_panel(*k)
    detail[name(k)] = {**table[k], "regions": {x: rg[x] for x in rg if "2" in x or x == "mBF"},
                       "delta_vs_v3": {x: {"delta": d[x]["delta"], "ci95": d[x]["ci95"]} for x in KEYS} if d else None,
                       "roi_delta_vs_v3": roi_ci(rI[k], rI[base]) if k != base else None,
                       "delta_vs_ens_w6": {x: {"delta": dw[x]["delta"], "ci95": dw[x]["ci95"]} for x in KEYS},
                       "roi_delta_vs_ens_w6": roi_ci(rI[k], roi_iou(w6_cms))}
    log(f"detail {name(k)}")
rg6 = region_panel(pm=w6)
detail["ens_w6 (filtered, reference)"] = {**summary(w6_cms), "regions": {x: rg6[x] for x in rg6 if "2" in x or x == "mBF"}}

# ROIs that change with the best pooled option
changes = []
for k in dict.fromkeys([W6_SETTING, best_pooled]):
    for j in range(len(ROIS)):
        if abs(rI[k][j] - rI[base][j]) > 0.005:
            has_is = opts[base][j][2].sum() > 0
            changes.append([name(k), str(roi_names[j]), str(roi_src[j]), bool(has_is), float(rI[base][j]), float(rI[k][j]),
                            float(ev.class_scores(opts[base][j])["iou"][2]), float(ev.class_scores(opts[k][j])["iou"][2])])

res = {"grid": {name(k): {"mIoU": table[k]["mIoU"], "roi_mIoU": table[k]["roi_mIoU"], "IoU_2": table[k]["IoU"][2]} for k in opts},
       "detail": detail, "honest_pooled": h_pooled, "honest_roi": h_roi,
       "best_pooled": name(best_pooled), "best_roi": name(best_roi), "roi_changes": changes,
       "check": {"v3_alone": v3_m, "ens_w6_filtered": w6_m}}
(F / "filter_v3.json").write_text(json.dumps(res, indent=1, default=float))

fd = lambda d, nd=4: f"{d['delta']:+.{nd}f} ({d['ci95'][0]:+.{nd}f} to {d['ci95'][1]:+.{nd}f})"
fh = lambda h: f"gain {h['gain_mean']:+.4f} ± {h['gain_sd']:.4f}, ahead {h['ahead']}/{h['repeats']}; picks {h['picked']}"
md = ["# v3 + the In situ filter of ens_w6 (Validation only)", "",
      f"v3 alone reproduced: {v3_m:.6f}; filtered ens_w6 reproduced: {w6_m:.6f}. Share = v3's own p(IS)/(p(IS)+p(Inv)). "
      f"Grid A in {AREAS} x t in {SHARES} ({len(opts)} options).", "",
      "| Option | mIoU | Δ vs v3 (95% CI) | Δ vs ens_w6 (95% CI) | In situ | Normal | IS→Inv | per-ROI mIoU | Δ per-ROI vs v3 (95% CI) | Δ per-ROI vs ens_w6 (95% CI) | worst-10% ROI | In situ lesion F1 | found / predicted In situ regions | "
      + " | ".join(f"{s} mIoU (IS)" for s in SRCS) + " |",
      "|---|" + "--:|" * (12 + len(SRCS))]
for nm, r in detail.items():
    rg = r["regions"]
    md.append(f"| {nm} | {r['mIoU']:.4f} | {fd(r['delta_vs_v3']['mIoU']) if r.get('delta_vs_v3') else ''} | "
              f"{fd(r['delta_vs_ens_w6']['mIoU']) if r.get('delta_vs_ens_w6') else ''} | {r['IoU'][2]:.3f} | {r['IoU'][3]:.3f} | "
              f"{r['insitu_as_invasive']:.3f} | {r['roi_mIoU']:.3f} | {fd(r['roi_delta_vs_v3'], 3) if r.get('roi_delta_vs_v3') else ''} | "
              f"{fd(r['roi_delta_vs_ens_w6'], 3) if r.get('roi_delta_vs_ens_w6') else ''} | {r['roi_mIoU_worst10']:.3f} | "
              f"{rg.get('lesion_F1_2', float('nan')):.3f} | {rg.get('found_2', '')} / {rg.get('pred_lesions_2', rg.get('n_pred_2', ''))} | "
              + " | ".join(f"{r[s + '_mIoU']:.3f} ({r[s + '_insitu']:.3f})" for s in SRCS) + " |")
md += ["", f"Best on all of Validation: pooled {name(best_pooled)}; per-ROI {name(best_roi)}.", "",
       "Honest pick vs v3 alone (pooled mIoU): " + fh(h_pooled), "",
       "Honest pick vs v3 alone (per-ROI mIoU): " + fh(h_roi), "",
       "ROIs whose mIoU changes by more than 0.005:", "",
       "| Option | ROI | source | In situ in truth | ROI mIoU v3 → option | In situ IoU v3 → option |", "|---|---|---|---|--:|--:|"]
f3 = lambda x: "–" if np.isnan(x) else f"{x:.3f}"
for c in sorted(changes, key=lambda c: (c[0], c[5] - c[4])):
    md.append(f"| {c[0]} | {c[1]} | {c[2]} | {'yes' if c[3] else 'no'} | {c[4]:.3f} → {c[5]:.3f} | {f3(c[6])} → {f3(c[7])} |")
md += ["", "Full grid (pooled mIoU / per-ROI mIoU):", "", "| A \\ t | " + " | ".join(str(t) for t in SHARES) + " |",
       "|--:|" + "--:|" * len(SHARES)]
for a in AREAS:
    md.append(f"| {a} | " + " | ".join(f"{table[(a, t)]['mIoU']:.4f} / {table[(a, t)]['roi_mIoU']:.3f}" for t in SHARES) + " |")
(F / "filter_v3.md").write_text("\n".join(md) + "\n")
log("wrote filter_v3.{md,json}")
