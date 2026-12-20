"""2026-12-19 ablations and fixes of ens_w6 (Validation only, CPU, read-only on outputs/).

Run from the live repo root:  .venv/bin/python ~/abl2/abl2_analysis.py   (writes ~/abl2/abl2_results.{json,md})
Each section runs only when its files exist, so it can run after any stage of run_abl2.sh.

  E4  In situ share from UNI2-h 512 px without the loss (U42-44, tta): the missing cell of the 2 x 2
      {512, 1024 px} x {no loss, loss}. The other three cells come from ~/w6/fuse_results.json.
  FP  square In situ false positives of ens_w6:
      (a) the In situ models predicted with overlapping 1024 px windows (slide, Gaussian-weighted) instead of
          each 512 px patch alone (tta);
      (b) on each stitched ROI, In situ components smaller than A px, or whose mean In situ share r is
          below t, are relabelled to the best other class of the fused probabilities.
      Every option is compared with ens_w6 (paired patient bootstrap) and one is picked honestly (on half the
      patients, scored on the other half, 20 halves). Pooled mIoU decides; per-ROI mIoU and the In situ
      lesion metrics are reported because the false positives hurt those most.
  E1  H-optimus-0 against DINOv2 ViT-g/14 with natural-image weights (same timm architecture, recipe and
      decoder), 3 seeds each, tta, final.pt: difference of 3-seed means with a patient bootstrap.
  E2  UNI2-h decoder: UPerNet (week 4) against UPerNet without pyramid pooling and a SegFormer-style MLP head,
      3 seeds each, tta, final.pt.
  SW  subtype loss weights at 1024 px: (0.25, In situ x2), (1, x2), (0.5, x1) against week 6's (0.5, x2), as
      single models (3 seeds) and as the In situ source of the fusion (a in 0.25..1), with an honest pick.
  PH  Phikon-v2 + UPerNet with the near-baseline recipe (t1_pfm_r0) against the control (t1_sf2_r0, the B3
      recipe), 3 seeds each, best.pt, plain, from the per-patch confusion matrices saved in training.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src import evaluation as ev  # noqa: E402
from src.data import load_manifest  # noqa: E402
from src.infer import load_masks  # noqa: E402
import ensemble as E  # noqa: E402

OUT, A2 = ROOT / "outputs", Path.home() / "abl2"
CHUNK, N_BOOT, REPEATS, THRESH = 32, 2000, 20, 0.0134
SEEDS = (42, 43, 44)
U, H = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
C = "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{}"
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
A = (0.25, 0.5, 0.75, 1.0)
AREAS = (0, 2000, 5000, 10000, 20000, 50000)
SHARES = (0.0, 0.6, 0.7, 0.8)

t0 = time.time()
log = lambda m: print(f"{m} | {time.time() - t0:.0f}s", flush=True)
masks, ds = load_masks(E.DATA_ROOT, "validation")
ids = list(ds.ids)
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
man = load_manifest(str(E.DATA_ROOT)).set_index("patch_id").loc[ids].reset_index()
n, uniq, SRCS = len(ids), np.array(sorted(set(patients.tolist()))), sorted(set(sources.tolist()))
res, md = {}, ["# 2026-12-19 ablations and fixes of ens_w6 (Validation only)", ""]
seeds_of = lambda pat: [pat.format(s) for s in SEEDS]

# ------------------------------------------------------------------------------------------ helpers
_P = {}


def prob(r):
    """r = run or run@mode (default tta); None when the file is missing."""
    run, mode = (r.split("@") + ["tta"])[:2]
    if r not in _P:
        f = OUT / run / f"probs_validation_{mode}.npy"
        _P[r] = np.load(f, mmap_mode="r") if f.exists() else None
    return _P[r]


have = lambda runs: all(prob(r) is not None for r in runs)
mean_probs = lambda runs, i: sum(prob(r)[i:i + CHUNK].astype(np.float32) for r in runs) / len(runs)


def fuse(p, q, a):
    """ens_w6's fusion (scripts/ensemble.py fuse_subtype): the In situ share inside the tumour from q."""
    tum = p[:, 1] + p[:, 2]
    r = (1 - a) * p[:, 2] / np.maximum(tum, 1e-6) + a * q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
    p[:, 1], p[:, 2] = tum * (1 - r), tum * r
    return p, r


def cms_avg(runs):
    pred = np.empty((n, 512, 512), np.uint8)
    for i in range(0, n, CHUNK):
        pred[i:i + CHUNK] = np.round(mean_probs(runs, i)).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def cms_fused(src, a=1.0, maps=False):
    """Per-patch cms of the fusion of ens_w4 (U + H) with the In situ share of `src` (mean of runs);
    with maps, also the prediction, the best class other than In situ, and the share (x255)."""
    pred = np.empty((n, 512, 512), np.uint8)
    alt = np.empty_like(pred) if maps else None
    share = np.empty_like(pred) if maps else None
    for i in range(0, n, CHUNK):
        p = mean_probs([U, H], i)
        if src and a:
            p, r = fuse(p, mean_probs(src, i), a)
        pu = np.round(p).astype(np.uint8)
        pred[i:i + CHUNK] = pu.argmax(1)
        if maps:
            share[i:i + CHUNK] = np.round(np.clip(r, 0, 1) * 255).astype(np.uint8)
            pu[:, 2] = 0
            alt[i:i + CHUNK] = pu.argmax(1)
    c = ev.per_patch_cm(pred, masks)
    return (c, pred, alt, share) if maps else c


def summary(cms, units=None):
    """Pooled panel; cms are per patch (units None) or per ROI (units = ROI patients' sources)."""
    src = sources if units is None else units
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1)),
           "invasive_as_insitu": float(cm[1, 2] / max(cm[1].sum(), 1))}
    for s in SRCS:
        ps = ev.panel_from_cm(cms[src == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"] = ps["mIoU"], ps["IoU_2"]
    return row


def per_patient(cms, pats=None):
    pats = patients if pats is None else pats
    return np.stack([cms[pats == p].sum(0) for p in uniq])


def group_delta(a_list, b_list, keys=KEYS + ["insitu_as_invasive"]):
    """Mean over A's seeds minus mean over B's seeds, on the same resampled patients (compare_w6.py)."""
    pa, pb = [per_patient(c) for c in a_list], [per_patient(c) for c in b_list]

    def score(per, idx):
        cm = per[idx].sum(0)
        m = ev.panel_from_cm(cm)
        m["insitu_as_invasive"] = cm[2, 1] / max(cm[2].sum(), 1)
        return np.array([m[k] for k in keys])

    diff = lambda idx: np.mean([score(p, idx) for p in pa], 0) - np.mean([score(p, idx) for p in pb], 0)
    full = diff(np.arange(len(uniq)))
    rng = np.random.default_rng(0)
    d = np.stack([diff(rng.integers(0, len(uniq), len(uniq))) for _ in range(N_BOOT)])
    return {k: {"delta": float(full[i]), "ci95": [float(np.nanpercentile(d[:, i], 2.5)),
                                                  float(np.nanpercentile(d[:, i], 97.5))]} for i, k in enumerate(keys)}


def honest(per, ref, repeats=REPEATS):
    """Best option on half the patients, scored on the other half against `ref` (per: name -> per-patient cms)."""
    names = list(per)
    miou = lambda k, idx: ev.panel_from_cm(per[k][idx].sum(0))["mIoU"]
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(repeats):
        perm = rng.permutation(len(uniq))
        ha, hb = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
        best = max(names, key=lambda k: miou(k, ha))
        picks.append((best, miou(best, hb) - miou(ref, hb)))
    g = np.array([x for _, x in picks])
    counts = {}
    for p, _ in picks:
        counts[p] = counts.get(p, 0) + 1
    return {"picked": counts, "gain_mean": float(g.mean()), "gain_sd": float(g.std(ddof=1)),
            "ahead": int((g > 0).sum()), "repeats": repeats, "options": len(names)}


fmt_d = lambda d, k="mIoU", nd=4: f"{d[k]['delta']:+.{nd}f} ({d[k]['ci95'][0]:+.{nd}f} to {d[k]['ci95'][1]:+.{nd}f})"
fmt_h = lambda h: (f"gain {h['gain_mean']:+.4f} ± {h['gain_sd']:.4f}, ahead {h['ahead']}/{h['repeats']} "
                   f"({h['options']} options); picks {h['picked']}")


def row_md(name, r, delta=None):
    return (f"| {name} | {r['mIoU']:.4f} | {fmt_d(delta) if delta else ''} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
            + f" | {r['insitu_as_invasive']:.3f} | " + " | ".join(f"{r[s + '_mIoU']:.3f} / {r[s + '_insitu']:.3f}" for s in SRCS) + " |")


HEAD = ("| Option | mIoU | Δ (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | "
        + " | ".join(f"{s} mIoU / IS" for s in SRCS) + " |\n|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(SRCS))


def groups_section(title, groups, pairs, note):
    """Single models, 3 seeds per group, and differences of seed means."""
    out = {"single": {}, "pairs": {}}
    cms = {}
    for g, pat in groups.items():
        runs = [r for r in seeds_of(pat) if prob(r) is not None]
        if not runs:
            continue
        for r in runs:
            if r not in CMS1:
                CMS1[r] = cms_avg([r])
            cms[r] = CMS1[r]
        rows = {r: summary(cms[r]) for r in runs}
        m = np.array([x["mIoU"] for x in rows.values()])
        out["single"][g] = {"runs": rows, "n": len(runs), "mIoU_mean": float(m.mean()),
                            "mIoU_sd": float(m.std(ddof=1)) if len(m) > 1 else None,
                            "IoU_mean": np.mean([x["IoU"] for x in rows.values()], 0).tolist(),
                            "insitu_as_invasive": float(np.mean([x["insitu_as_invasive"] for x in rows.values()])),
                            **{f"{s}_{k}": float(np.mean([x[f'{s}_{k}'] for x in rows.values()]))
                               for s in SRCS for k in ("mIoU", "insitu")}}
        log(f"{title} {g}: {m.mean():.4f} over {len(runs)}")
    for a, b in pairs:
        if a in out["single"] and b in out["single"]:
            ra = [r for r in seeds_of(groups[a]) if r in cms]
            rb = [r for r in seeds_of(groups[b]) if r in cms]
            out["pairs"][f"{a} - {b}"] = {**group_delta([cms[r] for r in ra], [cms[r] for r in rb]), "seeds": [len(ra), len(rb)]}
    if not out["single"]:
        return None
    md.extend([f"## {title}", "", note, "",
               "| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | "
               + " | ".join(f"{s} mIoU / IS" for s in SRCS) + " |", "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(SRCS)])
    for g, s in out["single"].items():
        sd = f" ({s['mIoU_sd']:.4f})" if s["mIoU_sd"] is not None else ""
        md.append(f"| {g} | {s['n']} | {s['mIoU_mean']:.4f}{sd} | " + " | ".join(f"{x:.3f}" for x in s["IoU_mean"])
                  + f" | {s['insitu_as_invasive']:.3f} | " + " | ".join(f"{s[x + '_mIoU']:.3f} / {s[x + '_insitu']:.3f}" for x in SRCS) + " |")
    md.extend(["", "Per seed: " + "; ".join(f"{r}: {x['mIoU']:.4f}" for s in out["single"].values() for r, x in s["runs"].items()), "",
               f"Differences of seed means (patient bootstrap 95% CI; a recipe change counts when the mIoU gain > {THRESH}):", ""])
    for name, d in out["pairs"].items():
        md.append(f"- **{name}** ({d['seeds'][0]} vs {d['seeds'][1]} seeds): mIoU {fmt_d(d)}; "
                  + ", ".join(f"{k} {fmt_d(d, k, 3)}" for k in KEYS[1:] + ["insitu_as_invasive"]))
    md.append("")
    return out


CMS1 = {}
ref_ok = have([U, H] + seeds_of(C))
if ref_ok:
    CW6 = cms_fused(seeds_of(C), 1.0)
    W6 = summary(CW6)
    log(f"ens_w6 reproduced: {W6['mIoU']:.4f}")
    res["ens_w6"] = W6

# ------------------------------------------------------------------------------------------ E4
U3 = seeds_of("w_uni2h_e6_lr5e-05_base_sd{}")
if ref_ok and have(U3):
    rows, per = {}, {}
    for a in A:
        c = cms_fused(U3, a)
        d = ev.paired_bootstrap(c, [CW6], patients, KEYS, n_boot=N_BOOT, seed=0)
        rows[f"512, no loss, a={a}"] = {**summary(c), "delta_vs_ens_w6": {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in KEYS}}
        log(f"E4 512 no loss a={a}: {rows[f'512, no loss, a={a}']['mIoU']:.4f}")
    prev = json.loads((Path.home() / "w6" / "fuse_results.json").read_text())["fused"]
    cell = lambda k: prev[k]["mIoU"] if k in prev else float("nan")
    res["E4"] = {"new": rows, "week6": {k: prev[k]["mIoU"] for k in prev}}
    md.extend(["## E4. In situ source: {512, 1024 px} x {no loss, subtype loss} (fusion a = 1)", "",
               "| In situ share from (3-seed mean) | no loss | subtype loss (0.5, In situ x2) |", "|---|--:|--:|",
               f"| 512 px patches | **{rows['512, no loss, a=1.0']['mIoU']:.4f}** (new) | {cell('512 + subtype loss, a=1.0'):.4f} |",
               f"| 1024 px ROI crops | {cell('c1024 (no new loss), a=1.0'):.4f} | {cell('c1024 + subtype loss, a=1.0'):.4f} (= ens_w6) |",
               f"| none (ens_w4) | {cell('ens_w4 (reference)'):.4f} | |", "", HEAD])
    for k, r in rows.items():
        md.append(row_md(k + " (Δ vs ens_w6)", r, r["delta_vs_ens_w6"]))
    md.append("")

# ------------------------------------------------------------------------------------------ FP
ROIS = []
for roi, rows_ in man.groupby("roi_id", sort=False):
    idx = rows_.index.to_numpy()
    ROIS.append((roi, idx, rows_[["y", "x", "crop_height", "crop_width"]].to_numpy(),
                 int(rows_["roi_height"].iloc[0]), int(rows_["roi_width"].iloc[0]), patients[idx[0]], sources[idx[0]]))
roi_pat = np.array([r[5] for r in ROIS])
roi_src = np.array([r[6] for r in ROIS])
roi_names = np.array([r[0] for r in ROIS])
GT = {r[0]: ev.stitch([masks[i] for i in r[1]], r[2], r[3], r[4], 255) for r in ROIS}


def cm4(g, p):
    return np.bincount(g.astype(np.int64) * 4 + p, minlength=16).reshape(4, 4)


def component_tables(pred, alt, share):
    """Per ROI: the cm, and per In situ component: area, mean share, cm change if relabelled to alt."""
    tabs = []
    for roi, idx, boxes, h, w, _, _ in ROIS:
        g = GT[roi]
        p = ev.stitch([pred[i] for i in idx], boxes, h, w, 255)
        al = ev.stitch([alt[i] for i in idx], boxes, h, w, 255)
        sh = ev.stitch([share[i] for i in idx], boxes, h, w, 0)
        valid = (g != 255) & (p != 255)
        base = cm4(g[valid], p[valid])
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


def region_panel(maps, amin, tmin):
    """Stitched-ROI lesion and boundary metrics of one filter option (ev.region_counts)."""
    pred, alt, share = maps
    bnd, les = 0, 0
    for roi, idx, boxes, h, w, _, _ in ROIS:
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
        b, l_ = ev.region_counts(p, GT[roi])
        bnd, les = bnd + b, les + l_
    return ev.summarize_regions(bnd, les)


fp_sources = {"tta": seeds_of(C), "slide": [r + "@slide" for r in seeds_of(C)]}
# after the loss-weight sweep: the In situ share from all 12 c1024 + loss runs (4 weights x 3 seeds)
ALL12 = [r for w in ("0.5w2", "0.25w2", "1w2", "0.5w1") for r in seeds_of(f"w6_uni2h_e6_lr5e-05_c1024_subtype{w}_sd{{}}")]
if have(ALL12):
    fp_sources["tta12"] = ALL12
if ref_ok and have(fp_sources["slide"]):
    opts, maps_of, tabs_of = {}, {}, {}
    for sname, runs in fp_sources.items():
        c, pred, alt, share = cms_fused(runs, 1.0, maps=True)
        maps_of[sname] = (pred, alt, share)
        tabs_of[sname] = component_tables(pred, alt, share)
        for amin in AREAS:
            for tmin in SHARES:
                opts[(sname, amin, tmin)] = option_cms(tabs_of[sname], amin, tmin)
        log(f"FP {sname}: {ev.panel_from_cm(c.sum(0))['mIoU']:.4f}")
    base_key = ("tta", 0, 0.0)
    assert abs(ev.panel_from_cm(opts[base_key].sum(0))["mIoU"] - W6["mIoU"]) < 1e-9, "ROI-level cms do not reproduce ens_w6"
    name = lambda k: f"In situ models {k[0]}, drop In situ components < {k[1]} px or mean share < {k[2]}"
    table = {}
    for k, c in opts.items():
        pooled = ev.panel_from_cm(c.sum(0))
        roi = ev.unit_scores(c, roi_names)
        table[k] = {"mIoU": pooled["mIoU"], "IoU_2": pooled["IoU_2"], "roi_mIoU": roi["mIoU"],
                    "roi_mIoU_worst10": roi["mIoU_worst10"], "IoU_3": pooled["IoU_3"]}
    per = {name(k): per_patient(c, roi_pat) for k, c in opts.items()}
    h = honest(per, name(base_key))
    # the same on per-ROI mIoU (the false positives cost whole ROIs): pick on half the patients' ROIs
    roi_iou = {k: np.array([ev.nanmean(ev.class_scores(m)["iou"]) for m in c]) for k, c in opts.items()}
    rois_of = [np.flatnonzero(roi_pat == p) for p in uniq]
    roi_mean = lambda k, idx: ev.nanmean(roi_iou[k][np.concatenate([rois_of[i] for i in idx])])
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(REPEATS):
        perm = rng.permutation(len(uniq))
        ha, hb = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
        best = max(opts, key=lambda k: roi_mean(k, ha))
        picks.append((name(best), roi_mean(best, hb) - roi_mean(base_key, hb)))
    g = np.array([x for _, x in picks])
    cnt = {}
    for p, _ in picks:
        cnt[p] = cnt.get(p, 0) + 1
    h_roi = {"picked": cnt, "gain_mean": float(g.mean()), "gain_sd": float(g.std(ddof=1)), "ahead": int((g > 0).sum()),
             "repeats": REPEATS, "options": len(opts)}

    def roi_ci(k):
        rng = np.random.default_rng(0)
        full = roi_mean(k, np.arange(len(uniq))) - roi_mean(base_key, np.arange(len(uniq)))
        d = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(uniq), len(uniq))
            d.append(roi_mean(k, idx) - roi_mean(base_key, idx))
        return {"delta": float(full), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    best_pooled = max(opts, key=lambda k: table[k]["mIoU"])
    best_roi = max(opts, key=lambda k: table[k]["roi_mIoU"])
    best_filter = [max((k for k in opts if k[0] == s and (k[1] or k[2])), key=lambda k: table[k]["mIoU"]) for s in fp_sources]
    show = list(dict.fromkeys([base_key, ("slide", 0, 0.0), best_pooled, best_roi] + best_filter))
    detail = {}
    for k in show:
        d = ev.paired_bootstrap(opts[k], [opts[base_key]], roi_pat, KEYS, n_boot=N_BOOT, seed=0) if k != base_key else None
        regions = region_panel(maps_of[k[0]], k[1], k[2])
        detail[name(k)] = {**table[k], **summary(opts[k], roi_src), "regions": {x: regions[x] for x in regions if "2" in x or x == "mBF"},
                           "delta_vs_ens_w6": {x: {"delta": d[x]["delta"], "ci95": d[x]["ci95"]} for x in KEYS} if d else None,
                           "roi_delta_vs_ens_w6": roi_ci(k) if k != base_key else None}
        log(f"FP detail {name(k)}")
    res["FP"] = {"grid": {name(k): v for k, v in table.items()}, "detail": detail, "honest": h, "honest_roi": h_roi,
                 "best_pooled": name(best_pooled), "best_roi": name(best_roi)}
    md.extend(["## FP. Square In situ false positives", "",
               "Grid: In situ models predicted per patch (tta, as in ens_w6), with overlapping 1024 px windows (slide), or per patch with all 12 c1024 + loss runs of the weight sweep averaged (tta12); "
               f"In situ components of the stitched ROI dropped when smaller than A px (A in {AREAS}) or when their mean "
               f"In situ share is below t (t in {SHARES}); dropped pixels take the best other class. "
               f"{len(opts)} options; ens_w6 = tta, A = 0, t = 0.", "",
               "| Option | mIoU | Δ vs ens_w6 (95% CI) | In situ | Normal | per-ROI mIoU | Δ per-ROI (95% CI) | worst-10% ROI | In situ lesion F1 | found / predicted In situ regions |",
               "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"])
    for nm, r in detail.items():
        rg = r["regions"]
        md.append(f"| {nm} | {r['mIoU']:.4f} | {fmt_d(r['delta_vs_ens_w6']) if r['delta_vs_ens_w6'] else ''} | {r['IoU_2']:.3f} | "
                  f"{r['IoU_3']:.3f} | {r['roi_mIoU']:.3f} | {fmt_d({'mIoU': r['roi_delta_vs_ens_w6']}, nd=3) if r['roi_delta_vs_ens_w6'] else ''} | "
                  f"{r['roi_mIoU_worst10']:.3f} | {rg.get('lesion_F1_2', float('nan')):.3f} | "
                  f"{rg.get('found_2', '')} / {rg.get('pred_lesions_2', rg.get('n_pred_2', ''))} |")
    md.extend(["", f"Best on all of Validation: pooled mIoU {name(best_pooled)}; per-ROI mIoU {name(best_roi)}.", "",
               "Honest pick vs ens_w6 (pooled mIoU): " + fmt_h(h), "",
               "Honest pick vs ens_w6 (per-ROI mIoU, picked and scored on per-ROI mIoU): " + fmt_h(h_roi), ""])
    for k in dict.fromkeys([best_pooled, best_roi]):
        has_is = np.array([m[2].sum() > 0 for m in opts[base_key]])
        rows_ = [(roi_names[j], roi_src[j], has_is[j], roi_iou[base_key][j], roi_iou[k][j],
                  ev.class_scores(opts[base_key][j])["iou"][2], ev.class_scores(opts[k][j])["iou"][2])
                 for j in range(len(ROIS)) if abs(roi_iou[k][j] - roi_iou[base_key][j]) > 0.005]
        md.extend([f"ROIs whose mIoU changes by more than 0.005 with {name(k)}:", "",
                   "| ROI | source | In situ in truth | ROI mIoU ens_w6 → option | In situ IoU ens_w6 → option |", "|---|---|---|--:|--:|"])
        f3 = lambda x: "–" if np.isnan(x) else f"{x:.3f}"
        for r_ in sorted(rows_, key=lambda x: x[4] - x[3]):
            md.append(f"| {r_[0]} | {r_[1]} | {'yes' if r_[2] else 'no'} | {r_[3]:.3f} → {r_[4]:.3f} | {f3(r_[5])} → {f3(r_[6])} |")
        md.append("")
        res["FP"].setdefault("roi_changes", {})[name(k)] = [[str(x) if i < 2 else (bool(x) if i == 2 else float(x)) for i, x in enumerate(r_)] for r_ in rows_]
    md.extend(["Full grid (pooled mIoU / per-ROI mIoU):", "", "| Source | A \\ t | " + " | ".join(str(t) for t in SHARES) + " |",
               "|---|--:|" + "--:|" * len(SHARES)])
    for s in fp_sources:
        for amin in AREAS:
            md.append(f"| {s} | {amin} | " + " | ".join(f"{table[(s, amin, t)]['mIoU']:.4f} / {table[(s, amin, t)]['roi_mIoU']:.3f}" for t in SHARES) + " |")
    md.append("")
    del maps_of

# ------------------------------------------------------------------------------------------ E1, E2
r = groups_section("E1. Pathology pre-training: H-optimus-0 vs DINOv2 ViT-g/14 (natural images)",
                   {"H-optimus-0 (pathology, 500k+ WSIs)": "w_hopt0_e6_lr5e-05_base_sd{}",
                    "DINOv2 ViT-g/14 reg4 (natural images, LVD-142M)": "a1_dinov2g_e6_lr5e-05_base_sd{}"},
                   [("H-optimus-0 (pathology, 500k+ WSIs)", "DINOv2 ViT-g/14 reg4 (natural images, LVD-142M)")],
                   "Same timm architecture (vit_giant_patch14_reg4_dinov2), layers 9/19/29/39, UPerNet, week-4 recipe "
                   "(6 epochs, encoder LR 5e-5, EMA, batch 8 x 2); tta, final.pt.")
if r:
    res["E1"] = r
r = groups_section("E2. Decoder on UNI2-h",
                   {"UPerNet (PPM + FPN, week 4)": "w_uni2h_e6_lr5e-05_base_sd{}",
                    "UPerNet without pyramid pooling": "a2_uni2h_e6_lr5e-05_noppm_sd{}",
                    "SegFormer-style MLP head": "a2_uni2h_e6_lr5e-05_mlp_sd{}"},
                   [("UPerNet (PPM + FPN, week 4)", "UPerNet without pyramid pooling"),
                    ("UPerNet (PPM + FPN, week 4)", "SegFormer-style MLP head"),
                    ("UPerNet without pyramid pooling", "SegFormer-style MLP head")],
                   "Week-4 UNI2-h recipe; only model.decoder changes; tta, final.pt. "
                   "Read: UPerNet - no-PPM = what pyramid pooling (the DeepLabV3+/PSP idea) adds; "
                   "no-PPM - MLP = what the FPN top-down pathway with 3x3 convs (the U-Net skip idea) adds.")
if r:
    res["E2"] = r

# ------------------------------------------------------------------------------------------ SW
SWS = {"0.5, In situ x2 (week 6, ens_w6)": C,
       "0.25, In situ x2": "w6_uni2h_e6_lr5e-05_c1024_subtype0.25w2_sd{}",
       "1, In situ x2": "w6_uni2h_e6_lr5e-05_c1024_subtype1w2_sd{}",
       "0.5, In situ x1": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w1_sd{}"}
avail = {k: v for k, v in SWS.items() if have(seeds_of(v))}
if ref_ok and len(avail) > 1:
    r = groups_section("SW. Subtype loss weights at 1024 px, single models", avail,
                       [(k, "0.5, In situ x2 (week 6, ens_w6)") for k in avail if k != "0.5, In situ x2 (week 6, ens_w6)"],
                       "UNI2-h c1024 recipe + subtype loss (weight, In situ weight inside it); tta, final.pt.")
    fused, per = {}, {"ens_w4 (a = 0)": per_patient(cms_fused(None, 0))}
    srcs = {k: seeds_of(v) for k, v in avail.items()}
    if have(ALL12):
        srcs["all 4 weights (12 runs)"] = ALL12
    for k, runs in srcs.items():
        for a in A:
            c = CW6 if (runs == seeds_of(C) and a == 1.0) else cms_fused(runs, a)
            nm = f"{k}, a={a}"
            d = ev.paired_bootstrap(c, [CW6], patients, KEYS, n_boot=N_BOOT, seed=0) if c is not CW6 else None
            fused[nm] = {**summary(c), "delta_vs_ens_w6": {x: {"delta": d[x]["delta"], "ci95": d[x]["ci95"]} for x in KEYS} if d else None}
            per[nm] = per_patient(c)
            log(f"SW fusion {nm}: {fused[nm]['mIoU']:.4f}")
    h = honest(per, "0.5, In situ x2 (week 6, ens_w6), a=1.0")
    res["SW"] = {**r, "fused": fused, "honest": h}
    md.extend(["### As the In situ source of the fusion (Δ vs ens_w6)", "", HEAD])
    for k, v in fused.items():
        md.append(row_md(k, v, v["delta_vs_ens_w6"]))
    md.extend(["", "Honest pick vs ens_w6 (source and a on half the patients, incl. ens_w4): " + fmt_h(h), ""])

# ------------------------------------------------------------------------------------------ PH
def cms_best(run):
    f = OUT / run / "patch_cm_best.npz"
    if not f.exists():
        return None
    z = np.load(f)
    pos = {pid: i for i, pid in enumerate(z["ids"].tolist())}
    if any(i not in pos for i in ids):
        return None
    return z["cm"][[pos[i] for i in ids]].astype(np.int64)


PHG = {"Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0)": "t1_pfm_r0_sd{}",
       "SegFormer MiT-B2, B3 recipe (control, t1_sf2_r0)": "t1_sf2_r0_sd{}"}
ph = {g: {r: cms_best(r) for r in seeds_of(p)} for g, p in PHG.items()}
ph = {g: {r: c for r, c in d.items() if c is not None} for g, d in ph.items()}
if all(len(d) == 3 for d in ph.values()):
    (ga, da), (gb, db) = ph.items()
    rows = {g: {r: summary(c) for r, c in d.items()} for g, d in ph.items()}
    delta = group_delta(list(da.values()), list(db.values()))
    rerun = cms_best("t1_pfm_r0_sd42_rerun")
    res["PH"] = {"single": rows, "delta": delta,
                 "rerun_sd42": summary(rerun) if rerun is not None else None}
    md.extend(["## PH. Phikon-v2 + UPerNet with the near-baseline recipe vs the control (B3 recipe)", "",
               "t1_pfm_r0: Phikon-v2 ViT-L + UPerNet, 10 epochs, LR 2e-5, batch 8, no EMA, warm-up 200 steps (close to the "
               "B3 baseline's schedule). Control: SegFormer MiT-B2 with the B3 recipe. Both best.pt (best Validation epoch), "
               "plain, from the per-patch confusion matrices written in training.", "",
               "| Setting | seed | mIoU | Other | Invasive | In situ | Normal | IS→Inv | " + " | ".join(f"{s} mIoU / IS" for s in SRCS) + " |",
               "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(SRCS)])
    for g, d in rows.items():
        for rn, x in d.items():
            md.append(f"| {g} | {rn[-2:]} | {x['mIoU']:.4f} | " + " | ".join(f"{v:.3f}" for v in x["IoU"])
                      + f" | {x['insitu_as_invasive']:.3f} | " + " | ".join(f"{x[s + '_mIoU']:.3f} / {x[s + '_insitu']:.3f}" for s in SRCS) + " |")
        m = np.array([x["mIoU"] for x in d.values()])
        md.append(f"| {g}, mean (sd) | | **{m.mean():.4f}** ({m.std(ddof=1):.4f}) | | | | | | " + " | " * (len(SRCS) - 1) + " |")
    md.extend(["", f"- **{ga} − {gb}**: mIoU {fmt_d(delta)}; " + ", ".join(f"{k} {fmt_d(delta, k, 3)}" for k in KEYS[1:] + ["insitu_as_invasive"])])
    if rerun is not None:
        md.append(f"- Reproducibility: t1_pfm_r0 seed 42 retrained with today's code: {summary(rerun)['mIoU']:.4f} "
                  f"(original {rows[ga]['t1_pfm_r0_sd42']['mIoU']:.4f}).")
    md.append("")

(A2 / "abl2_results.json").write_text(json.dumps(res, indent=1, default=float))
(A2 / "abl2_results.md").write_text("\n".join(md) + "\n")
log("written ~/abl2/abl2_results.{json,md}")
