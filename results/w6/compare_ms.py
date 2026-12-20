"""Wider-view inference on the ens_w4 members (Validation only, CPU, read-only on outputs/).

Run from the live repo root:  .venv/bin/python ~/w6/compare_ms.py   (writes ~/w6/ms_results.{json,md})

U, H = the ens_w4 members (tta, native view). U75/H75, U50/H50 = the same weights at view scale
0.75 / 0.5 (src/infer.py predict_context), from ~/w6/outputs. Two ways to use the wider views:
  avg      average all views (plain probability mean, as ensemble.py does)
  subtype  hierarchical: keep the native views for Other / Normal and for how much is tumour
           (p1 + p2), but split the tumour between Invasive and In situ by the ratio
           r = (1 - a) * r_native + a * r_wide
Every fixed combination is scored like decide_final check A (no class bias, paired patient bootstrap
of the delta vs ens_w4). The weight (w for avg, a for subtype) is also chosen on one half of the
patients and scored on the other half, 20 halves, as decide_final check B.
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
files = {"U": OUT / U / "probs_validation_tta.npy", "H": OUT / H / "probs_validation_tta.npy"}
for s in (75, 50):
    files[f"U{s}"] = W6 / "outputs" / U / f"probs_validation_tta_s{s}.npy"
    files[f"H{s}"] = W6 / "outputs" / H / f"probs_validation_tta_s{s}.npy"
t0 = time.time()
P = {k: np.load(v, mmap_mode="r") for k, v in files.items()}
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
n = len(patients)


def probs_chunk(spec, i):
    """spec: ("avg", {key: weight}) or ("subtype", native keys, wide keys, a)."""
    if spec[0] == "avg":
        w = spec[1]
        return sum(v * P[k][i:i + CHUNK].astype(np.float32) for k, v in w.items()) / sum(w.values())
    _, nat, wide, a = spec
    p = sum(P[k][i:i + CHUNK].astype(np.float32) for k in nat) / len(nat)
    q = sum(P[k][i:i + CHUNK].astype(np.float32) for k in wide) / len(wide)
    tum = p[:, 1] + p[:, 2]
    r = (1 - a) * p[:, 2] / np.maximum(tum, 1e-6) + a * q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
    p[:, 1], p[:, 2] = tum * (1 - r), tum * r
    return p


def cms_of(spec):
    pred = np.zeros((n, 512, 512), dtype=np.uint8)
    for i in range(0, n, CHUNK):
        pred[i:i + CHUNK] = np.round(probs_chunk(spec, i)).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1)),
           "invasive_as_insitu": float(cm[1, 2] / max(cm[1].sum(), 1))}
    for s in sorted(set(sources)):
        ps = ev.panel_from_cm(cms[sources == s].sum(0))
        row[f"{s}_mIoU"], row[f"{s}_insitu"] = ps["mIoU"], ps["IoU_2"]
    return row


miou = lambda cm: ev.panel_from_cm(cm)["mIoU"]
ref = ("avg", {"U": 1, "H": 1})
combos = {
    "ens_w4 (reference)": ref,
    "UNI2-h alone": ("avg", {"U": 1}), "UNI2-h s75 alone": ("avg", {"U75": 1}), "UNI2-h s50 alone": ("avg", {"U50": 1}),
    "H-optimus-0 alone": ("avg", {"H": 1}), "H-optimus-0 s75 alone": ("avg", {"H75": 1}),
    "H-optimus-0 s50 alone": ("avg", {"H50": 1}),
    "avg: ens_w4 + s75 views": ("avg", {"U": 1, "H": 1, "U75": 1, "H75": 1}),
    "avg: ens_w4 + s50 views": ("avg", {"U": 1, "H": 1, "U50": 1, "H50": 1}),
    "avg: ens_w4 + s75 + s50 views": ("avg", {"U": 1, "H": 1, "U75": 1, "H75": 1, "U50": 1, "H50": 1}),
    "subtype from s75 (a=0.5)": ("subtype", ["U", "H"], ["U75", "H75"], 0.5),
    "subtype from s75 (a=1)": ("subtype", ["U", "H"], ["U75", "H75"], 1.0),
    "subtype from s50 (a=0.5)": ("subtype", ["U", "H"], ["U50", "H50"], 0.5),
    "subtype from s50 (a=1)": ("subtype", ["U", "H"], ["U50", "H50"], 1.0),
    "subtype from s75+s50 (a=1)": ("subtype", ["U", "H"], ["U75", "H75", "U50", "H50"], 1.0),
}
cms = {}
for name, spec in combos.items():
    cms[name] = cms_of(spec)
    print(f"{name}: mIoU {miou(cms[name].sum(0)):.4f} | {time.time() - t0:.0f}s", flush=True)

keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
results = {}
for name, c in cms.items():
    row = summary(c)
    if name != "ens_w4 (reference)":
        d = ev.paired_bootstrap(c, [cms["ens_w4 (reference)"]], patients, keys, n_boot=N_BOOT, seed=0)
        row["delta"] = {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in keys}
    results[name] = row

uniq = np.array(sorted(set(patients.tolist())))
sweeps = {
    "avg s75 (weight w per wide view)": [("avg", {"U": 1, "H": 1, "U75": w, "H75": w}) if w else ref for w in (0, 0.25, 0.5, 1, 2)],
    "avg s50 (weight w per wide view)": [("avg", {"U": 1, "H": 1, "U50": w, "H50": w}) if w else ref for w in (0, 0.25, 0.5, 1, 2)],
    "subtype s75 (a)": [("subtype", ["U", "H"], ["U75", "H75"], a) for a in (0, 0.25, 0.5, 0.75, 1)],
    "subtype s50 (a)": [("subtype", ["U", "H"], ["U50", "H50"], a) for a in (0, 0.25, 0.5, 0.75, 1)],
}
grid = {"avg s75 (weight w per wide view)": (0, 0.25, 0.5, 1, 2), "avg s50 (weight w per wide view)": (0, 0.25, 0.5, 1, 2),
        "subtype s75 (a)": (0, 0.25, 0.5, 0.75, 1), "subtype s50 (a)": (0, 0.25, 0.5, 0.75, 1)}
sweep_res = {}
for label, specs in sweeps.items():
    per = [cms_of(s) for s in specs]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(REPEATS):
        a = np.isin(patients, rng.permutation(uniq)[: len(uniq) // 2])
        b = ~a
        j = max(range(len(per)), key=lambda j: miou(per[j][a].sum(0)))
        rows.append((grid[label][j], miou(per[j][b].sum(0)) - miou(per[0][b].sum(0))))
    gain = np.array([g for _, g in rows])
    sweep_res[label] = {"full_validation": {str(v): {"mIoU": miou(c.sum(0)), "insitu": ev.panel_from_cm(c.sum(0))["IoU_2"],
                                                     "normal": ev.panel_from_cm(c.sum(0))["IoU_3"]}
                                            for v, c in zip(grid[label], per)},
                        "chosen": [v for v, _ in rows], "gain_mean": float(gain.mean()),
                        "gain_sd": float(gain.std(ddof=1)), "ahead": int((gain > 0).sum()), "repeats": REPEATS}
    print(f"sweep {label}: {sweep_res[label]['gain_mean']:+.4f} +- {sweep_res[label]['gain_sd']:.4f}, "
          f"ahead {sweep_res[label]['ahead']}/{REPEATS} | {time.time() - t0:.0f}s", flush=True)

(W6 / "ms_results.json").write_text(json.dumps({"fixed": results, "sweep": sweep_res}, indent=1))
srcs = sorted(set(sources))
L = ["| Combination | mIoU | Δ vs ens_w4 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | Inv→IS | "
     + " | ".join(f"{s} IS" for s in srcs) + " |", "|---|" + "--:|" * (8 + len(srcs))]
for name, r in results.items():
    d = r.get("delta", {}).get("mIoU")
    ds_ = f"{d['delta']:+.4f} ({d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})" if d else ""
    L.append(f"| {name} | {r['mIoU']:.4f} | {ds_} | " + " | ".join(f"{x:.3f}" for x in r["IoU"])
             + f" | {r['insitu_as_invasive']:.3f} | {r['invasive_as_insitu']:.3f} | "
             + " | ".join(f"{r[s + '_insitu']:.3f}" for s in srcs) + " |")
L += ["", "Per-class Δ vs ens_w4 (95% CI):", ""]
for name, r in results.items():
    if "delta" in r:
        L.append(f"- {name}: " + ", ".join(f"{k} {r['delta'][k]['delta']:+.3f} ({r['delta'][k]['ci95'][0]:+.3f} to {r['delta'][k]['ci95'][1]:+.3f})" for k in keys[1:]))
L += ["", "Weight chosen on half the patients, scored on the other half (20 halves):", ""]
for label, s in sweep_res.items():
    L.append(f"- {label}: gain {s['gain_mean']:+.4f} ± {s['gain_sd']:.4f}, ahead {s['ahead']}/20, chosen {s['chosen']}; full Val "
             + ", ".join(f"{k}: {v['mIoU']:.4f} (IS {v['insitu']:.3f}, N {v['normal']:.3f})" for k, v in s["full_validation"].items()))
(W6 / "ms_results.md").write_text("\n".join(L) + "\n")
print("written", time.time() - t0)
