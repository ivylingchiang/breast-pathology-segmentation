"""Does UNI2-h + HED/colour (b1's ud4 augs) help the ensembles? Validation only, CPU, read-only on outputs/.

Run from the live repo root:  .venv/bin/python ~/b1_check/ens_b1.py   (writes ~/b1_check/ens_results.{json,md})

U = UNI2-h base sd43 and H = H-optimus-0 base sd43 (the ens_w4 members), all tta probs, no bias.
X = HED/colour UNI2-h (b1d_..._hed_sd42-44); B = the same recipe without HED (w_uni2h base sd42-44).
"mean3" = the 3 seeds averaged into one vote (no seed is picked).

A. Plain averaging (as ens_w4):
   ens_w4 = U+H; H+X sdNN and H+X mean3 replace U; ens_w4 + X mean3 adds one vote.
   Matched controls swap X for B (H+B sd42/sd44, H+B mean3, ens_w4 + B mean3; H+B sd43 = ens_w4),
   so a gain from seed averaging or an extra member is not credited to HED.
B. Week-6 hierarchical fusion (~/w6/fuse_w6.py, a = 1): a base ensemble decides Other, Normal gland and
   the tumour amount; the In situ share inside tumour comes from the mean of the 3 UNI2-h
   c1024 + subtype-loss seeds. Bases: ens_w4 (reproduces week 6's 0.6549), H+X mean3, ens_w4 + X mean3,
   and the controls H+B mean3, ens_w4 + B mean3.
Scoring like decide_final: paired patient bootstrap vs ens_w4 (check A) and vs the matched control;
honest pick (best option on half the patients, scored on the other half vs ens_w4, 20 halves; check B),
once over all options and once over the A options only.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "ML2026-Pathology-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src import evaluation as ev  # noqa: E402
from src.infer import load_masks  # noqa: E402
import ensemble as E  # noqa: E402

OUT, B1 = ROOT / "outputs", Path.home() / "b1_check"
CHUNK, N_BOOT, REPEATS = 32, 2000, 20
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
U, H = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
X = {s: f"b1d_uni2h_e6_lr5e-05_hed_sd{s}" for s in (42, 43, 44)}
BS = {s: f"w_uni2h_e6_lr5e-05_base_sd{s}" for s in (42, 43, 44)}
C1024 = [f"w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{s}" for s in (42, 43, 44)]
t0 = time.time()
P = {r: np.load(OUT / r / "probs_validation_tta.npy", mmap_mode="r")
     for r in {U, H, *X.values(), *BS.values(), *C1024}}
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
n, uniq = len(patients), np.array(sorted(set(patients.tolist())))
srcs = sorted(set(sources.tolist()))
assert all(len(p) == n for p in P.values())
xm = {r: 1 / 3 for r in X.values()}
bm = {r: 1 / 3 for r in BS.values()}


def add(*ws):
    """Sum weight dicts (B's seed 43 is U itself, so {U: 1, **bm} would drop U's own vote)."""
    out = {}
    for w in ws:
        for r, v in w.items():
            out[r] = out.get(r, 0) + v
    return out


# name -> (kind, base weights, matched control or None)
REF = "ens_w4 = U + H (reference)"
OPTS = {
    REF: ("A", {U: 1, H: 1}, None),
    **{f"H + X sd{s} (replaces U)": ("A", {H: 1, X[s]: 1}, REF if s == 43 else f"H + B sd{s} (control)") for s in (42, 43, 44)},
    "H + B sd42 (control)": ("A", {H: 1, BS[42]: 1}, None),
    "H + B sd44 (control)": ("A", {H: 1, BS[44]: 1}, None),
    "H + X mean3 (replaces U)": ("A", add({H: 1}, xm), "H + B mean3 (control)"),
    "H + B mean3 (control)": ("A", add({H: 1}, bm), None),
    "ens_w4 + X mean3": ("A", add({U: 1, H: 1}, xm), "ens_w4 + B mean3 (control)"),
    "ens_w4 + B mean3 (control)": ("A", add({U: 1, H: 1}, bm), None),
    "fusion on ens_w4 (week 6)": ("F", {U: 1, H: 1}, None),
    "fusion on H + X mean3": ("F", add({H: 1}, xm), "fusion on H + B mean3 (control)"),
    "fusion on H + B mean3 (control)": ("F", add({H: 1}, bm), None),
    "fusion on ens_w4 + X mean3": ("F", add({U: 1, H: 1}, xm), "fusion on ens_w4 + B mean3 (control)"),
    "fusion on ens_w4 + B mean3 (control)": ("F", add({U: 1, H: 1}, bm), None),
}
for _name, (_k, _w, _c) in OPTS.items():  # every vote counted once: "ens_w4 + ..." has 3 votes, the rest 2
    _votes = 3 if "ens_w4 + " in _name else 2
    assert abs(sum(_w.values()) - _votes) < 1e-9, (_name, _w)


def wmean(weights, i):
    tot = sum(weights.values())
    return sum(w * P[r][i:i + CHUNK].astype(np.float32) for r, w in weights.items()) / tot


def cms_of(kind, weights):
    pred = np.zeros((n, 512, 512), dtype=np.uint8)
    for i in range(0, n, CHUNK):
        p = wmean(weights, i)
        if kind == "F":  # a = 1: the In situ share inside tumour comes from the c1024 + subtype seeds
            q = wmean({r: 1 for r in C1024}, i)
            tum = p[:, 1] + p[:, 2]
            r = q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
            p[:, 1], p[:, 2] = tum * (1 - r), tum * r
        # uint8 rounding as in scripts/ensemble.py and fuse_w6.py
        pred[i:i + CHUNK] = np.round(p).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1))}
    for s in srcs:
        ps = ev.panel_from_cm(cms[sources == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"], row[f"{s}_normal"] = ps["mIoU"], ps["IoU_2"], ps["IoU_3"]
    return row


cms = {}
for name, (kind, w, _) in OPTS.items():
    cms[name] = cms_of(kind, w)
    print(f"{name}: {ev.panel_from_cm(cms[name].sum(0))['mIoU']:.4f} | {time.time() - t0:.0f}s", flush=True)

res = {}
for name, (kind, w, ctrl) in OPTS.items():
    row = summary(cms[name])
    for tag, other in (("vs_ens_w4", REF), ("vs_control", ctrl)):
        if other and other != name:
            d = ev.paired_bootstrap(cms[name], [cms[other]], patients, KEYS, n_boot=N_BOOT, seed=0)
            row[tag] = {"against": other, **{k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in KEYS}}
    res[name] = row

per = {k: np.stack([c[patients == p].sum(0) for p in uniq]) for k, c in cms.items()}
miou_idx = lambda k, idx: ev.panel_from_cm(per[k][idx].sum(0))["mIoU"]


def honest(names):
    rng = np.random.default_rng(0)
    picks = []
    for _ in range(REPEATS):
        perm = rng.permutation(len(uniq))
        ha, hb = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
        best = max(names, key=lambda k: miou_idx(k, ha))
        picks.append((best, miou_idx(best, hb) - miou_idx(REF, hb)))
    gain = np.array([g for _, g in picks])
    counts = {}
    for p, _ in picks:
        counts[p] = counts.get(p, 0) + 1
    return {"options": len(names), "gain_mean": float(gain.mean()), "gain_sd": float(gain.std(ddof=1)),
            "ahead": int((gain > 0).sum()), "repeats": REPEATS, "picked": counts}


hon = {"all options": honest(list(OPTS)),
       "plain averaging only (A)": honest([k for k, v in OPTS.items() if v[0] == "A"])}
(B1 / "ens_results.json").write_text(json.dumps({"options": res, "honest": hon}, indent=1, default=float))

fmt = lambda d: f"{d['delta']:+.4f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"
L = ["# UNI2-h + HED/colour in the ensembles (Validation, tta, no bias)", "",
     "U = UNI2-h base sd43, H = H-optimus-0 base sd43 (ens_w4). X = UNI2-h + HED/colour, B = UNI2-h base (control);"
     " mean3 = 3 seeds averaged into one vote. Fusion = week-6 hierarchical fusion (a = 1, In situ share from the"
     " 3 c1024 + subtype seeds).", "",
     "| Option | mIoU | Δ vs ens_w4 (95% CI) | Δ vs matched control (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | "
     + " | ".join(f"{s} mIoU / IS / N" for s in srcs) + " |",
     "|---|--:|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
for name, r in res.items():
    a = fmt(r["vs_ens_w4"]["mIoU"]) if "vs_ens_w4" in r else ""
    c = fmt(r["vs_control"]["mIoU"]) if "vs_control" in r else ""
    L.append(f"| {name} | {r['mIoU']:.4f} | {a} | {c} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
             + f" | {r['insitu_as_invasive']:.3f} | "
             + " | ".join(f"{r[s + '_mIoU']:.3f} / {r[s + '_insitu']:.3f} / {r[s + '_normal']:.3f}" for s in srcs) + " |")
L += ["", "## Honest pick (chosen on half the patients, scored on the other half vs ens_w4)", ""]
for k, h in hon.items():
    L.append(f"- {k} ({h['options']} options incl. ens_w4): gain {h['gain_mean']:+.4f} ± {h['gain_sd']:.4f}, "
             f"ahead {h['ahead']}/{h['repeats']}; picked {h['picked']}")
(B1 / "ens_results.md").write_text("\n".join(L) + "\n")
print("written", B1 / "ens_results.md", f"{time.time() - t0:.0f}s")
