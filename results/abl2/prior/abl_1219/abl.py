"""Cheap ablations of the final model ens_w6 (Validation only, CPU, read-only on outputs/).

Run from the live repo root:  .venv/bin/python ~/abl_1219/abl.py   (writes ~/abl_1219/abl_results.{json,md})

ens_w6 (results/ensembles/ens_w6/ensemble.json): the mean of U43 and H43 (UNI2-h and H-optimus-0 base
seed 43, tta) decides Other, Normal gland and the tumour amount p1 + p2; inside the tumour the In situ
share comes from the mean of the three UNI2-h c1024 + subtype-loss seeds C42-44 (tta), weight a = 1.
  A1 leave one part out: the fusion (= ens_w4), H, U, the 3-seed mean of the In situ models; and the In situ
     models used as plain members instead of the fusion.
  A2 seed luck: ens_w4 and ens_w6 for all 9 (U seed, H seed) pairs, and with every seed averaged
     (U mean3 + H mean3), which needs no seed choice at all.
  A3 two encoders or just two models: same-encoder seed pairs (U+U, H+H) against cross pairs (U+H),
     plain averaging, as differences of group means with a patient bootstrap.
  A4 TTA: plain against tta for each model, for ens_w4 and for ens_w6.
Probabilities are averaged and rounded to uint8 as in scripts/ensemble.py. Each option is compared with a
paired patient bootstrap (2000 resamples) against ens_w6 or against its matched counterpart.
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

OUT, AB = ROOT / "outputs", Path.home() / "abl_1219"
CHUNK, N_BOOT = 32, 2000
SEEDS = (42, 43, 44)
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
t0 = time.time()

U = {s: f"w_uni2h_e6_lr5e-05_base_sd{s}" for s in SEEDS}
H = {s: f"w_hopt0_e6_lr5e-05_base_sd{s}" for s in SEEDS}
C = {s: f"w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{s}" for s in SEEDS}
P = {}


def k(run, mode="tta"):
    key = f"{run}:{mode}"
    if key not in P:
        f = OUT / run / f"probs_validation_{mode}.npy"
        if not f.exists():
            return None
        P[key] = np.load(f, mmap_mode="r")
    return key


masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
n, uniq = len(patients), np.array(sorted(set(patients.tolist())))
srcs = sorted(set(sources.tolist()))


def wmean(weights, i):
    tot = sum(weights.values())
    return sum(w * P[key][i:i + CHUNK].astype(np.float32) for key, w in weights.items()) / tot


def cms_of(base, sub=None):
    pred = np.zeros((n, 512, 512), dtype=np.uint8)
    for i in range(0, n, CHUNK):
        p = wmean(base, i)
        if sub:  # a = 1: In situ share inside the tumour from the In situ models
            q = wmean({key: 1 for key in sub}, i)
            tum = p[:, 1] + p[:, 2]
            r = q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
            p[:, 1], p[:, 2] = tum * (1 - r), tum * r
        pred[i:i + CHUNK] = np.round(p).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1))}
    for s in srcs:
        ps = ev.panel_from_cm(cms[sources == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"] = ps["mIoU"], ps["IoU_2"]
    return row


def per_patient(cms):
    return np.stack([cms[patients == p].sum(0) for p in uniq])


CACHE = {}


def get(name, base, sub=None):
    if name not in CACHE:
        CACHE[name] = cms_of(base, sub)
        print(f"{name}: {ev.panel_from_cm(CACHE[name].sum(0))['mIoU']:.4f} | {time.time() - t0:.0f}s", flush=True)
    return CACHE[name]


def paired(a, b):
    d = ev.paired_bootstrap(CACHE[a], [CACHE[b]], patients, KEYS, n_boot=N_BOOT, seed=0)
    return {kk: {"delta": d[kk]["delta"], "ci95": d[kk]["ci95"]} for kk in KEYS}


def group_delta(names_a, names_b):
    """Mean over A minus mean over B, both recomputed on the same resampled patients."""
    pa, pb = [per_patient(CACHE[x]) for x in names_a], [per_patient(CACHE[x]) for x in names_b]

    def score(per, idx):
        m = ev.panel_from_cm(per[idx].sum(0))
        return np.array([m[kk] for kk in KEYS])

    def diff(idx):
        return np.mean([score(p, idx) for p in pa], 0) - np.mean([score(p, idx) for p in pb], 0)

    full = diff(np.arange(len(uniq)))
    rng = np.random.default_rng(0)
    boot = np.stack([diff(rng.integers(0, len(uniq), len(uniq))) for _ in range(N_BOOT)])
    return {kk: {"delta": float(full[i]), "ci95": [float(np.nanpercentile(boot[:, i], 2.5)),
                                                   float(np.nanpercentile(boot[:, i], 97.5))]}
            for i, kk in enumerate(KEYS)}


Ct = [k(C[s]) for s in SEEDS]
REF, W4 = "ens_w6 (final)", "ens_w4 (= ens_w6 without the fusion)"
get(REF, {k(U[43]): 1, k(H[43]): 1}, Ct)
get(W4, {k(U[43]): 1, k(H[43]): 1})
# the fusion and ens_w4 must match the published numbers
for name, want in ((REF, 0.6549), (W4, 0.6254)):
    got = ev.panel_from_cm(CACHE[name].sum(0))["mIoU"]
    assert abs(got - want) < 6e-5, f"{name}: {got:.5f} != published {want}"

res = {"A1": {}, "A2": {}, "A3": {}, "A4": {}}

# ---- A1: leave one part out -------------------------------------------------------------------------
a1 = {
    W4: None,
    "without H-optimus-0 (U43 + fusion)": ({k(U[43]): 1}, Ct),
    "without UNI2-h (H43 + fusion)": ({k(H[43]): 1}, Ct),
    "UNI2-h U43 alone": ({k(U[43]): 1}, None),
    "H-optimus-0 H43 alone": ({k(H[43]): 1}, None),
    **{f"In situ share from C{s} only (no 3-seed mean)": ({k(U[43]): 1, k(H[43]): 1}, [k(C[s])]) for s in SEEDS},
    "In situ models as plain members (U43 + H43 + C mean3, no fusion)":
        ({k(U[43]): 1, k(H[43]): 1, **{key: 1 / 3 for key in Ct}}, None),
    "In situ models alone (C mean3)": ({key: 1 / 3 for key in Ct}, None),
}
for name, spec in a1.items():
    if spec:
        get(name, *spec)
for name in [REF] + list(a1):
    row = summary(CACHE[name])
    if name != REF:
        row["vs_ens_w6"] = paired(name, REF)
    res["A1"][name] = row

# ---- A2: seed pairs --------------------------------------------------------------------------------
pair4, pair6 = {}, {}
for i in SEEDS:
    for j in SEEDS:
        n4 = W4 if (i, j) == (43, 43) else f"ens_w4 U{i}+H{j}"
        n6 = REF if (i, j) == (43, 43) else f"ens_w6 U{i}+H{j}"
        get(n4, {k(U[i]): 1, k(H[j]): 1})
        get(n6, {k(U[i]): 1, k(H[j]): 1}, Ct)
        pair4[(i, j)], pair6[(i, j)] = n4, n6
allseeds = {**{k(U[s]): 1 / 3 for s in SEEDS}, **{k(H[s]): 1 / 3 for s in SEEDS}}
NA4, NA6 = "ens_w4, every seed averaged (U mean3 + H mean3)", "ens_w6, every seed averaged (U mean3 + H mean3 + fusion)"
get(NA4, allseeds)
get(NA6, allseeds, Ct)
for lab, pairs, ref in (("ens_w4", pair4, W4), ("ens_w6", pair6, REF)):
    vals = {f"U{i}+H{j}": ev.panel_from_cm(CACHE[nm].sum(0))["mIoU"] for (i, j), nm in pairs.items()}
    arr = np.array(list(vals.values()))
    rank = 1 + int((arr > vals["U43+H43"]).sum())
    res["A2"][lab] = {"pairs": vals, "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
                      "min": float(arr.min()), "max": float(arr.max()), "rank_of_published": rank,
                      "mean_of_pairs_minus_published": group_delta(list(pairs.values()), [ref])}
for nm, ref in ((NA4, W4), (NA6, REF)):
    res["A2"][nm] = {**summary(CACHE[nm]), "vs_published": paired(nm, ref), "vs_ens_w6": paired(nm, REF)}

# ---- A3: same encoder vs two encoders ----------------------------------------------------------------
def single_name(enc, s):
    return f"UNI2-h U{s} alone" if enc == "U" else f"H-optimus-0 H{s} alone"


def check_single(name, run, mode):
    """A single model scored here must equal predict.py's saved metrics."""
    ref = json.loads((OUT / run / f"metrics_validation_{mode}.json").read_text())["mIoU"]
    assert abs(mio(name) - ref) < 1e-4, f"{name}: {mio(name):.5f} != {run} {mode} {ref:.5f}"


mio = lambda nm: ev.panel_from_cm(CACHE[nm].sum(0))["mIoU"]
singles = {}
for s in SEEDS:
    for enc, D in (("U", U), ("H", H)):
        nm = single_name(enc, s)
        get(nm, {k(D[s]): 1})
        check_single(nm, D[s], "tta")
        singles[f"{enc}{s}"] = nm
same = []
for enc, D in (("U", U), ("H", H)):
    for i, j in ((42, 43), (42, 44), (43, 44)):
        nm = f"{enc}{i}+{enc}{j} (same encoder)"
        get(nm, {k(D[i]): 1, k(D[j]): 1})
        same.append(nm)
cross = list(pair4.values())
res["A3"] = {
    "singles": {s: mio(nm) for s, nm in singles.items()},
    "same_encoder_pairs": {nm: mio(nm) for nm in same},
    "cross_pairs_mean": float(np.mean([mio(nm) for nm in cross])),
    "same_pairs_mean": float(np.mean([mio(nm) for nm in same])),
    "singles_mean": float(np.mean([mio(nm) for nm in singles.values()])),
    "cross_minus_same": group_delta(cross, same),
    "same_minus_singles": group_delta(same, list(singles.values())),
    "cross_minus_singles": group_delta(cross, list(singles.values())),
}

# ---- A4: TTA -----------------------------------------------------------------------------------------
a4 = []
plain_ok = all(k(r, "plain") for r in (U[43], H[43], *C.values()))
if plain_ok:
    Cp = [k(C[s], "plain") for s in SEEDS]
    models = [("UNI2-h U43", U[43], single_name("U", 43)), ("H-optimus-0 H43", H[43], single_name("H", 43))]
    models += [(f"In situ model C{s}", C[s], f"In situ model C{s} tta") for s in SEEDS]
    for lab, run, nt in models:
        get(nt, {k(run): 1})
        check_single(nt, run, "tta")
        npl = f"{lab} plain"
        get(npl, {k(run, "plain"): 1})
        check_single(npl, run, "plain")
        a4.append((npl, nt))
    get("ens_w4 plain", {k(U[43], "plain"): 1, k(H[43], "plain"): 1})
    a4.append(("ens_w4 plain", W4))
    get("ens_w6 all plain", {k(U[43], "plain"): 1, k(H[43], "plain"): 1}, Cp)
    a4.append(("ens_w6 all plain", REF))
    get("ens_w6 members plain, In situ models tta", {k(U[43], "plain"): 1, k(H[43], "plain"): 1}, Ct)
    a4.append(("ens_w6 members plain, In situ models tta", REF))
    get("ens_w6 members tta, In situ models plain", {k(U[43]): 1, k(H[43]): 1}, Cp)
    a4.append(("ens_w6 members tta, In situ models plain", REF))
    for npl, nt in a4:
        res["A4"][npl] = {"plain": summary(CACHE[npl]), "tta": summary(CACHE[nt]), "against": nt,
                          "plain_minus_tta": paired(npl, nt)}
else:
    res["A4"] = {"skipped": "plain probs missing"}

(AB / "abl_results.json").write_text(json.dumps(res, indent=1, default=float))

# ---- report ------------------------------------------------------------------------------------------
f = lambda d: f"{d['delta']:+.4f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"
L = ["# Cheap ablations of ens_w6 (Validation, no bias)", "",
     "U = UNI2-h base, H = H-optimus-0 base (512 px, 6 epochs), C = UNI2-h 1024 px + subtype loss; numbers are seeds."
     " ens_w6 = U43 + H43 (tta, averaged) with the In situ share inside the tumour from the mean of C42-44 (tta).",
     f"Reproduced: ens_w6 {mio(REF):.4f}, ens_w4 {mio(W4):.4f}. Paired patient bootstrap, {N_BOOT} resamples.", "",
     "## A1. Leave one part out (Δ vs ens_w6)", "",
     "| Option | mIoU | Δ vs ens_w6 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | "
     + " | ".join(f"{s} mIoU / IS" for s in srcs) + " |",
     "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
for nm, r in res["A1"].items():
    d = f(r["vs_ens_w6"]["mIoU"]) if "vs_ens_w6" in r else ""
    L.append(f"| {nm} | {r['mIoU']:.4f} | {d} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
             + f" | {r['insitu_as_invasive']:.3f} | " + " | ".join(f"{r[s + '_mIoU']:.3f} / {r[s + '_insitu']:.3f}" for s in srcs) + " |")
L += ["", "## A2. Seed luck: all 9 (U seed, H seed) pairs", "",
      "| | " + " | ".join(res["A2"]["ens_w4"]["pairs"]) + " | mean ± sd | rank of U43+H43 | mean of pairs − published (95% CI) |",
      "|---|" + "--:|" * (len(res["A2"]["ens_w4"]["pairs"]) + 3)]
for lab in ("ens_w4", "ens_w6"):
    a = res["A2"][lab]
    L.append(f"| {lab} | " + " | ".join(f"{v:.4f}" for v in a["pairs"].values())
             + f" | {a['mean']:.4f} ± {a['sd']:.4f} | {a['rank_of_published']} of 9 | {f(a['mean_of_pairs_minus_published']['mIoU'])} |")
L += ["", "No seed choice at all (every seed averaged):", ""]
for nm in (NA4, NA6):
    a = res["A2"][nm]
    L.append(f"- {nm}: {a['mIoU']:.4f}; vs the published version {f(a['vs_published']['mIoU'])}; vs ens_w6 {f(a['vs_ens_w6']['mIoU'])};"
             f" In situ {a['IoU'][2]:.3f}, Normal {a['IoU'][3]:.3f}")
a = res["A3"]
L += ["", "## A3. Two encoders or just two models (plain averaging, no fusion)", "",
      f"- Single models (6): mean {a['singles_mean']:.4f} (" + ", ".join(f"{s} {v:.4f}" for s, v in a["singles"].items()) + ")",
      f"- Same-encoder pairs (6): mean {a['same_pairs_mean']:.4f} (" + ", ".join(f"{s.split(' ')[0]} {v:.4f}" for s, v in a["same_encoder_pairs"].items()) + ")",
      f"- Cross pairs U+H (9): mean {a['cross_pairs_mean']:.4f}",
      f"- Same-encoder pair − single model: {f(a['same_minus_singles']['mIoU'])}",
      f"- Cross pair − single model: {f(a['cross_minus_singles']['mIoU'])}",
      f"- **Cross pair − same-encoder pair: {f(a['cross_minus_same']['mIoU'])}**;"
      f" In situ {f(a['cross_minus_same']['IoU_2'])}, Normal {f(a['cross_minus_same']['IoU_3'])}"]
L += ["", "## A4. TTA (8 flips/rotations) against plain", ""]
if "skipped" in res["A4"]:
    L.append("Skipped: plain probabilities missing.")
else:
    L += ["| Model | plain | tta | plain − tta (95% CI) | In situ plain / tta | Normal plain / tta |", "|---|--:|--:|--:|--:|--:|"]
    for nm, r in res["A4"].items():
        L.append(f"| {nm} (vs {r['against']}) | {r['plain']['mIoU']:.4f} | {r['tta']['mIoU']:.4f} | {f(r['plain_minus_tta']['mIoU'])} | "
                 f"{r['plain']['IoU'][2]:.3f} / {r['tta']['IoU'][2]:.3f} | {r['plain']['IoU'][3]:.3f} / {r['tta']['IoU'][3]:.3f} |")
(AB / "abl_results.md").write_text("\n".join(L) + "\n")
print("written", AB / "abl_results.md", f"{time.time() - t0:.0f}s")
