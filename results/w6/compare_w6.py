"""Week 6 (In situ): does the In situ vs Invasive loss help? Validation only, CPU, read-only on outputs/.

Run from the live repo root:  .venv/bin/python ~/w6/compare_w6.py   (writes ~/w6/w6_results.{json,md})

1. Single models, 3 seeds each, tta, no bias. Each new setting is compared with the same recipe
   without the loss (same seeds), as the week-4/5 screens were: difference of 3-seed means, with a
   patient bootstrap of that difference (both sides recomputed on the same resampled patients).
   The week-2 rule for calling a recipe change better: 3-seed mean gain > 0.0134.
2. Ensembles with the ens_w4 members (U = UNI2-h sd43, H = H-optimus-0 sd43): fixed combinations
   scored like decide_final check A (paired patient bootstrap vs ens_w4, no bias), and an honest
   pick: the best combination chosen on one half of the patients, scored on the other half
   (20 halves), against ens_w4 on the same half, as decide_final check B.
Runs without saved probs are left out, so this also works after stage 1 alone.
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

OUT, W6 = ROOT / "outputs", Path.home() / "w6"
CHUNK, N_BOOT, REPEATS, THRESH = 32, 2000, 20, 0.0134
SEEDS = (42, 43, 44)
GROUPS = {
    "UNI2-h 512 (control)": "w_uni2h_e6_lr5e-05_base_sd{}",
    "UNI2-h 512 + subtype loss": "w6_uni2h_e6_lr5e-05_subtype0.5w2_sd{}",
    "UNI2-h c1024 (control)": "w_uni2h_e6_lr5e-05_roicrop_c1024_sd{}",
    "UNI2-h c1024 + subtype loss": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{}",
}
PAIRS = [("UNI2-h 512 + subtype loss", "UNI2-h 512 (control)"),
         ("UNI2-h c1024 + subtype loss", "UNI2-h c1024 (control)"),
         ("UNI2-h c1024 + subtype loss", "UNI2-h 512 (control)")]
U, H = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]

t0 = time.time()
P = {}
for run in [U, H] + [p.format(s) for p in GROUPS.values() for s in SEEDS]:
    f = OUT / run / "probs_validation_tta.npy"
    if f.exists():
        P[run] = np.load(f, mmap_mode="r")
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
n, uniq = len(patients), np.array(sorted(set(patients.tolist())))
print(f"{len(P)} prob files | {time.time() - t0:.0f}s", flush=True)


def cms_of(weights):
    pred = np.zeros((n, 512, 512), dtype=np.uint8)
    tot = sum(weights.values())
    for i in range(0, n, CHUNK):
        acc = sum(w * P[k][i:i + CHUNK].astype(np.float32) for k, w in weights.items()) / tot
        pred[i:i + CHUNK] = np.round(acc).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1)),
           "invasive_as_insitu": float(cm[1, 2] / max(cm[1].sum(), 1))}
    for s in sorted(set(sources)):
        ps = ev.panel_from_cm(cms[sources == s].sum(0))
        row[f"{s}_insitu"], row[f"{s}_mIoU"] = ps["IoU_2"], ps["mIoU"]
    return row


def per_patient(cms):
    return np.stack([cms[patients == p].sum(0) for p in uniq])


def group_delta(a_list, b_list, keys=KEYS + ["insitu_as_invasive"]):
    """Mean over A's seeds minus mean over B's seeds, on the same resampled patients."""
    pa, pb = [per_patient(c) for c in a_list], [per_patient(c) for c in b_list]

    def score(per, idx):
        cm = per[idx].sum(0)
        m = ev.panel_from_cm(cm)
        m["insitu_as_invasive"] = cm[2, 1] / max(cm[2].sum(), 1)
        return np.array([m[k] for k in keys])

    def diff(idx):
        return np.mean([score(p, idx) for p in pa], 0) - np.mean([score(p, idx) for p in pb], 0)

    full = diff(np.arange(len(uniq)))
    rng = np.random.default_rng(0)
    d = np.stack([diff(rng.integers(0, len(uniq), len(uniq))) for _ in range(N_BOOT)])
    return {k: {"delta": float(full[i]), "ci95": [float(np.nanpercentile(d[:, i], 2.5)),
                                                  float(np.nanpercentile(d[:, i], 97.5))]}
            for i, k in enumerate(keys)}


# 1. single models
single, cms_run = {}, {}
for g, pat in GROUPS.items():
    runs = [pat.format(s) for s in SEEDS if pat.format(s) in P]
    if not runs:
        continue
    for r in runs:
        cms_run[r] = cms_of({r: 1})
    rows = {r: summary(cms_run[r]) for r in runs}
    arr = lambda f: np.array([f(x) for x in rows.values()])
    single[g] = {"runs": rows, "n": len(runs),
                 "mean": {"mIoU": float(arr(lambda x: x["mIoU"]).mean()),
                          "mIoU_sd": float(arr(lambda x: x["mIoU"]).std(ddof=1)) if len(runs) > 1 else None,
                          "IoU": arr(lambda x: x["IoU"]).mean(0).tolist(),
                          "insitu_as_invasive": float(arr(lambda x: x["insitu_as_invasive"]).mean()),
                          **{f"{s}_insitu": float(arr(lambda x: x[f"{s}_insitu"]).mean()) for s in sorted(set(sources))}}}
    print(f"{g}: {single[g]['mean']['mIoU']:.4f} over {len(runs)} | {time.time() - t0:.0f}s", flush=True)
pairs = {}
for a, b in PAIRS:
    ra = [GROUPS[a].format(s) for s in SEEDS if GROUPS[a].format(s) in cms_run]
    rb = [GROUPS[b].format(s) for s in SEEDS if GROUPS[b].format(s) in cms_run]
    if ra and rb:
        pairs[f"{a} - {b}"] = group_delta([cms_run[r] for r in ra], [cms_run[r] for r in rb])
        pairs[f"{a} - {b}"]["seeds"] = [len(ra), len(rb)]

# 2. ensembles with the ens_w4 members
ref_w = {U: 1, H: 1}
combos = {"ens_w4 (reference)": ref_w}
for g in ("UNI2-h 512 + subtype loss", "UNI2-h c1024 + subtype loss"):
    runs = [GROUPS[g].format(s) for s in SEEDS if GROUPS[g].format(s) in P]
    short = "512+sub" if "512" in g else "c1024+sub"
    for r in runs:
        combos[f"H + {short} sd{r[-2:]} (replaces UNI2-h)"] = {H: 1, r: 1}
        combos[f"ens_w4 + {short} sd{r[-2:]}"] = {U: 1, H: 1, r: 1}
    if len(runs) > 1:
        combos[f"ens_w4 + {short} mean of {len(runs)} (one vote)"] = {U: 1, H: 1, **{r: 1 / len(runs) for r in runs}}
cms_c = {}
for name, w in combos.items():
    cms_c[name] = cms_of(w)
    print(f"{name}: {ev.panel_from_cm(cms_c[name].sum(0))['mIoU']:.4f} | {time.time() - t0:.0f}s", flush=True)
ens = {}
for name, c in cms_c.items():
    row = summary(c)
    if name != "ens_w4 (reference)":
        d = ev.paired_bootstrap(c, [cms_c["ens_w4 (reference)"]], patients, KEYS, n_boot=N_BOOT, seed=0)
        row["delta"] = {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in KEYS}
    ens[name] = row
# honest pick over the whole pool
names = list(cms_c)
per = {k: per_patient(c) for k, c in cms_c.items()}
miou_idx = lambda k, idx: ev.panel_from_cm(per[k][idx].sum(0))["mIoU"]
rng = np.random.default_rng(0)
picks = []
for _ in range(REPEATS):
    perm = rng.permutation(len(uniq))
    a, b = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
    best = max(names, key=lambda k: miou_idx(k, a))
    picks.append((best, miou_idx(best, b) - miou_idx("ens_w4 (reference)", b)))
gain = np.array([g for _, g in picks])
honest = {"picked": [p for p, _ in picks], "gain_mean": float(gain.mean()), "gain_sd": float(gain.std(ddof=1)),
          "ahead": int((gain > 0).sum()), "repeats": REPEATS}

(W6 / "w6_results.json").write_text(json.dumps({"single": single, "pairs": pairs, "ensembles": ens, "honest": honest},
                                               indent=1, default=float))
srcs = sorted(set(sources))
L = ["# Week 6: In situ vs Invasive loss (Validation, tta, no bias)", "",
     "## Single models (mean of seeds)", "",
     "| Setting | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | " + " | ".join(f"{s} IS" for s in srcs) + " |",
     "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
for g, s in single.items():
    m = s["mean"]
    sd = f" ({m['mIoU_sd']:.4f})" if m["mIoU_sd"] is not None else ""
    L.append(f"| {g} | {s['n']} | {m['mIoU']:.4f}{sd} | " + " | ".join(f"{x:.3f}" for x in m["IoU"])
             + f" | {m['insitu_as_invasive']:.3f} | " + " | ".join(f"{m[x + '_insitu']:.3f}" for x in srcs) + " |")
L += ["", "Per seed: " + "; ".join(f"{r}: {x['mIoU']:.4f} (IS {x['IoU'][2]:.3f}, N {x['IoU'][3]:.3f})"
                                    for s in single.values() for r, x in s["runs"].items()), "",
      f"## Differences of seed means (patient bootstrap 95% CI; rule: mIoU gain > {THRESH})", ""]
for name, d in pairs.items():
    L.append(f"- {name} (seeds {d['seeds'][0]} vs {d['seeds'][1]}): " + ", ".join(
        f"{k} {d[k]['delta']:+.4f} ({d[k]['ci95'][0]:+.4f} to {d[k]['ci95'][1]:+.4f})" for k in KEYS + ["insitu_as_invasive"]))
L += ["", "## Ensembles with the ens_w4 members", "",
      "| Combination | mIoU | Δ vs ens_w4 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | " + " | ".join(f"{s} IS" for s in srcs) + " |",
      "|---|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
for name, r in ens.items():
    d = r.get("delta", {}).get("mIoU")
    dd = f"{d['delta']:+.4f} ({d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})" if d else ""
    L.append(f"| {name} | {r['mIoU']:.4f} | {dd} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
             + f" | {r['insitu_as_invasive']:.3f} | " + " | ".join(f"{r[x + '_insitu']:.3f}" for x in srcs) + " |")
L += ["", f"Honest pick (best of the {len(names)} combinations on half the patients, scored on the other half vs ens_w4): "
      f"gain {honest['gain_mean']:+.4f} ± {honest['gain_sd']:.4f}, ahead {honest['ahead']}/{REPEATS}; picks {honest['picked']}"]
(W6 / "w6_results.md").write_text("\n".join(L) + "\n")
print("written", time.time() - t0)
