"""Week 6 follow-up: keep ens_w4 for everything except the In situ / Invasive split (Validation, CPU).

ens_w4 (U + H, tta) decides Other, Normal gland and how much of each pixel is tumour (p1 + p2), as before.
Inside the tumour, the share that is In situ becomes r = (1 - a) * r_ens_w4 + a * r_new, where r_new
comes from the mean of the 3 seeds of a new model set (no seed is picked). So Normal gland and Other
cannot change by construction; only In situ vs Invasive moves.
Scored like decide_final: paired patient bootstrap vs ens_w4 for fixed a, and an honest pick (set and
a chosen on half the patients, scored on the other half, 20 halves).
Run from the live repo root: .venv/bin/python ~/w6/fuse_w6.py   (writes ~/w6/fuse_results.{json,md})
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
CHUNK, N_BOOT, REPEATS = 32, 2000, 20
U, H = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
SETS = {
    "c1024 + subtype loss": "w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{}",
    "c1024 (no new loss)": "w_uni2h_e6_lr5e-05_roicrop_c1024_sd{}",
    "512 + subtype loss": "w6_uni2h_e6_lr5e-05_subtype0.5w2_sd{}",
}
A = (0.25, 0.5, 0.75, 1.0)
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]

t0 = time.time()
P = {r: np.load(OUT / r / "probs_validation_tta.npy", mmap_mode="r")
     for r in [U, H] + [p.format(s) for p in SETS.values() for s in (42, 43, 44)]}
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
n, uniq = len(patients), np.array(sorted(set(patients.tolist())))


def mean_probs(runs, i):
    return sum(P[r][i:i + CHUNK].astype(np.float32) for r in runs) / len(runs)


def cms_of(new_runs, a):
    pred = np.zeros((n, 512, 512), dtype=np.uint8)
    for i in range(0, n, CHUNK):
        p = mean_probs([U, H], i)
        if a:
            q = mean_probs(new_runs, i)
            tum = p[:, 1] + p[:, 2]
            r = (1 - a) * p[:, 2] / np.maximum(tum, 1e-6) + a * q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
            p[:, 1], p[:, 2] = tum * (1 - r), tum * r
        pred[i:i + CHUNK] = np.round(p).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1)),
           "invasive_as_insitu": float(cm[1, 2] / max(cm[1].sum(), 1))}
    for s in sorted(set(sources)):
        row[f"{s}_insitu"] = ev.panel_from_cm(cms[sources == s].sum(0))["IoU_2"]
    return row


cms = {"ens_w4 (reference)": cms_of(None, 0)}
for name, pat in SETS.items():
    runs = [pat.format(s) for s in (42, 43, 44)]
    for a in A:
        cms[f"{name}, a={a}"] = cms_of(runs, a)
        print(f"{name}, a={a}: {ev.panel_from_cm(cms[f'{name}, a={a}'].sum(0))['mIoU']:.4f} | {time.time() - t0:.0f}s", flush=True)

res = {}
for name, c in cms.items():
    row = summary(c)
    if name != "ens_w4 (reference)":
        d = ev.paired_bootstrap(c, [cms["ens_w4 (reference)"]], patients, KEYS + [], n_boot=N_BOOT, seed=0)
        row["delta"] = {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in KEYS}
    res[name] = row

names = list(cms)
per = {k: np.stack([c[patients == p].sum(0) for p in uniq]) for k, c in cms.items()}
miou_idx = lambda k, idx: ev.panel_from_cm(per[k][idx].sum(0))["mIoU"]
rng = np.random.default_rng(0)
picks = []
for _ in range(REPEATS):
    perm = rng.permutation(len(uniq))
    ha, hb = perm[: len(uniq) // 2], perm[len(uniq) // 2:]
    best = max(names, key=lambda k: miou_idx(k, ha))
    picks.append((best, miou_idx(best, hb) - miou_idx("ens_w4 (reference)", hb)))
gain = np.array([g for _, g in picks])
honest = {"picked": [p for p, _ in picks], "gain_mean": float(gain.mean()), "gain_sd": float(gain.std(ddof=1)),
          "ahead": int((gain > 0).sum()), "repeats": REPEATS}

(W6 / "fuse_results.json").write_text(json.dumps({"fused": res, "honest": honest}, indent=1, default=float))
srcs = sorted(set(sources))
L = ["# ens_w4 with the In situ / Invasive split from a new model set (Validation, tta, no bias)", "",
     "| Combination | mIoU | Δ vs ens_w4 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | Inv→IS | Δ In situ (95% CI) | "
     + " | ".join(f"{s} IS" for s in srcs) + " |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|" + "--:|" * len(srcs)]
for name, r in res.items():
    d = r.get("delta", {})
    dm = f"{d['mIoU']['delta']:+.4f} ({d['mIoU']['ci95'][0]:+.4f} to {d['mIoU']['ci95'][1]:+.4f})" if d else ""
    di = f"{d['IoU_2']['delta']:+.3f} ({d['IoU_2']['ci95'][0]:+.3f} to {d['IoU_2']['ci95'][1]:+.3f})" if d else ""
    L.append(f"| {name} | {r['mIoU']:.4f} | {dm} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
             + f" | {r['insitu_as_invasive']:.3f} | {r['invasive_as_insitu']:.3f} | {di} | "
             + " | ".join(f"{r[s + '_insitu']:.3f}" for s in srcs) + " |")
L += ["", f"Honest pick (set and a chosen on half the patients among {len(names)} options incl. ens_w4, scored on the other half): "
      f"gain {honest['gain_mean']:+.4f} ± {honest['gain_sd']:.4f}, ahead {honest['ahead']}/{REPEATS}; picks {honest['picked']}"]
(W6 / "fuse_results.md").write_text("\n".join(L) + "\n")
print("written", time.time() - t0)
