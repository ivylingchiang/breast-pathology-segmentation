"""Does adding UNI2-h c1024 (1024 px ROI crops) to ens_w4 help? Validation only, CPU only, read-only.

Run from the live repo root:  .venv/bin/python ~/c1024_ens/compare.py  (writes ~/c1024_ens/results.{json,md})

Fixed combinations (no fitting), each scored like decide_final.py check A: no class bias,
paired patient bootstrap of Δ vs ens_w4 (2000 resamples). Matched controls add week 5's
UNI2-h roicrop512 runs (same recipe, 512 px) instead, so that a gain from "more members" is not
mistaken for a gain from the larger view.
Weight sweep: P = (U + H + w * mean(c1024 x 3)) / (2 + w). w is chosen on one half of the
patients and scored on the other half (20 halves, as decide_final check B), against w = 0 (ens_w4).
Nothing in outputs/ is written. Test is not touched.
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

OUT = ROOT / "outputs"
RES = Path.home() / "c1024_ens"
CHUNK = 32
N_BOOT = 2000
REPEATS = 20
NAMES = ["Other", "Invasive", "In situ", "Normal"]

U = "w_uni2h_e6_lr5e-05_base_sd43:tta"
H = "w_hopt0_e6_lr5e-05_base_sd43:tta"
C = [f"w_uni2h_e6_lr5e-05_roicrop_c1024_sd{s}:tta" for s in (42, 43, 44)]
R = [f"w_uni2h_e6_lr5e-05_roicrop_sd{s}:tta" for s in (42, 43, 44)]
F43 = "w_uni2h_e6_lr5e-05_adapter_frz_sd43:tta"

t0 = time.time()
probs = {}
for k in [U, H, F43] + C + R:
    run, mode = k.split(":")
    probs[k] = np.load(OUT / run / f"probs_validation_{mode}.npy", mmap_mode="r")
masks, ds = load_masks(E.DATA_ROOT, "validation")
patients = np.asarray(ds.patients)
sources = np.asarray(ds.sources)
n = len(patients)
print(f"loaded {len(probs)} prob files, {n} patches | {time.time() - t0:.0f}s", flush=True)


def pred_of(weights, in_situ_only=None):
    """Weighted mean of uint8 probs, rounded to uint8 like ensemble.ensemble_probs, then argmax (no bias).
    in_situ_only: (base weights, extra weights) -> the extra members add evidence to the In situ channel only."""
    out = np.zeros((n,) + probs[U].shape[2:], dtype=np.uint8)
    tot = sum(weights.values())
    for i in range(0, n, CHUNK):
        acc = sum(w * probs[k][i:i + CHUNK].astype(np.float32) for k, w in weights.items()) / tot
        if in_situ_only:
            extra = sum(w * probs[k][i:i + CHUNK, 2].astype(np.float32) for k, w in in_situ_only.items())
            acc[:, 2] = (acc[:, 2] * tot + extra) / (tot + sum(in_situ_only.values()))
        out[i:i + CHUNK] = np.round(acc).astype(np.uint8).argmax(1)
    return out


def cms_of(pred):
    return ev.per_patch_cm(pred, masks)


def summary(cms):
    cm = cms.sum(0)
    p = ev.panel_from_cm(cm)
    row = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{c}"] for c in range(4)],
           "insitu_as_invasive": float(cm[2, 1] / max(cm[2].sum(), 1))}
    for s in sorted(set(sources)):
        cs = cms[sources == s].sum(0)
        ps = ev.panel_from_cm(cs)
        row[f"{s}_mIoU"] = ps["mIoU"]
        row[f"{s}_insitu"] = ps["IoU_2"]
    return row


def miou_cm(cm):
    return ev.panel_from_cm(cm)["mIoU"]


ref_w = {U: 1, H: 1}
c_avg = {k: 1 / 3 for k in C}
r_avg = {k: 1 / 3 for k in R}
combos = {
    "ens_w4 (reference)": ref_w,
    "ens_w5 (stage 44 pick)": {U: 1, H: 1, C[0]: 1, F43: 1},
    "+ c1024 sd42": {U: 1, H: 1, C[0]: 1},
    "+ roicrop512 sd42 (control)": {U: 1, H: 1, R[0]: 1},
    "+ c1024 x3": {U: 1, H: 1, **{k: 1 for k in C}},
    "+ roicrop512 x3 (control)": {U: 1, H: 1, **{k: 1 for k in R}},
    "+ c1024 mean of 3 (one vote)": {U: 1, H: 1, **c_avg},
    "+ roicrop512 mean of 3 (one vote, control)": {U: 1, H: 1, **r_avg},
}
cms = {}
for name, w in combos.items():
    cms[name] = cms_of(pred_of(w))
    print(f"{name}: mIoU {miou_cm(cms[name].sum(0)):.4f} | {time.time() - t0:.0f}s", flush=True)
name = "c1024 mean of 3 on the In situ channel only"
cms[name] = cms_of(pred_of(ref_w, in_situ_only=c_avg))
print(f"{name}: mIoU {miou_cm(cms[name].sum(0)):.4f} | {time.time() - t0:.0f}s", flush=True)

ref = cms["ens_w4 (reference)"]
keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
results = {}
for name, c in cms.items():
    row = summary(c)
    if name != "ens_w4 (reference)":
        d = ev.paired_bootstrap(c, [ref], patients, keys, n_boot=N_BOOT, seed=0)
        row["delta"] = {k: {"delta": d[k]["delta"], "ci95": d[k]["ci95"]} for k in keys}
    results[name] = row

# Weight sweep with honest choice of w (chosen on half A, scored on half B).
W = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]
sweep = {}
for label, extra in (("c1024", C), ("roicrop512 (control)", R)):
    per_w = {}
    for w in W:
        weights = dict(ref_w)
        for k in extra:
            weights[k] = w / 3
        per_w[w] = cms_of(pred_of({k: v for k, v in weights.items() if v > 0}))
        print(f"sweep {label} w={w}: mIoU {miou_cm(per_w[w].sum(0)):.4f} | {time.time() - t0:.0f}s", flush=True)
    uniq = np.array(sorted(set(patients.tolist())))
    rng = np.random.default_rng(0)
    rows = []
    for r in range(REPEATS):
        a = np.isin(patients, rng.permutation(uniq)[: len(uniq) // 2])
        b = ~a
        best_w = max(W, key=lambda w: miou_cm(per_w[w][a].sum(0)))
        rows.append({"w": best_w, "B_tuned": miou_cm(per_w[best_w][b].sum(0)), "B_ref": miou_cm(per_w[0][b].sum(0))})
    gain = np.array([x["B_tuned"] - x["B_ref"] for x in rows])
    sweep[label] = {"full_validation_mIoU": {str(w): miou_cm(per_w[w].sum(0)) for w in W},
                    "full_validation_insitu": {str(w): ev.panel_from_cm(per_w[w].sum(0))["IoU_2"] for w in W},
                    "chosen_w": [x["w"] for x in rows], "gain_mean": float(gain.mean()),
                    "gain_sd": float(gain.std(ddof=1)), "ahead": int((gain > 0).sum()), "repeats": REPEATS}

RES.mkdir(exist_ok=True)
(RES / "results.json").write_text(json.dumps({"fixed": results, "sweep": sweep}, indent=1))

srcs = sorted(set(sources))
lines = ["# Adding UNI2-h c1024 to ens_w4 (Validation, no bias, tta)", "",
         "| Ensemble | mIoU | Δ vs ens_w4 (95% CI) | " + " | ".join(f"IoU {x}" for x in NAMES)
         + " | In situ→Invasive | " + " | ".join(f"{s} In situ" for s in srcs) + " | "
         + " | ".join(f"{s} mIoU" for s in srcs) + " |",
         "|---|--:|--:|" + "--:|" * (4 + 1 + 2 * len(srcs))]
for name, row in results.items():
    d = row.get("delta", {}).get("mIoU")
    ds_ = f"{d['delta']:+.4f} ({d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})" if d else ""
    lines.append(f"| {name} | {row['mIoU']:.4f} | {ds_} | " + " | ".join(f"{v:.3f}" for v in row["IoU"])
                 + f" | {row['insitu_as_invasive']:.3f} | " + " | ".join(f"{row[f'{s}_insitu']:.3f}" for s in srcs)
                 + " | " + " | ".join(f"{row[f'{s}_mIoU']:.3f}" for s in srcs) + " |")
lines += ["", "## Per-class Δ vs ens_w4 (95% CI)", "", "| Ensemble | " + " | ".join(NAMES) + " |", "|---|" + "--:|" * 4]
for name, row in results.items():
    if "delta" in row:
        lines.append(f"| {name} | " + " | ".join(
            f"{row['delta'][f'IoU_{c}']['delta']:+.3f} ({row['delta'][f'IoU_{c}']['ci95'][0]:+.3f} to {row['delta'][f'IoU_{c}']['ci95'][1]:+.3f})"
            for c in range(4)) + " |")
lines += ["", "## Weight sweep: P = (UNI2-h + H-optimus-0 + w × mean of the 3 extra runs) / (2 + w)", ""]
for label, s in sweep.items():
    lines.append(f"**{label}** — full Validation mIoU by w: " + ", ".join(
        f"{w}: {v:.4f}" for w, v in s["full_validation_mIoU"].items()))
    lines.append(f"In situ IoU by w: " + ", ".join(f"{w}: {v:.3f}" for w, v in s["full_validation_insitu"].items()))
    lines.append(f"w chosen on half A, scored on half B ({s['repeats']} halves): gain vs ens_w4 "
                 f"{s['gain_mean']:+.4f} ± {s['gain_sd']:.4f}, ahead in {s['ahead']}/{s['repeats']}; chosen w {s['chosen_w']}")
    lines.append("")
(RES / "results.md").write_text("\n".join(lines))
print("\n".join(lines))
print(f"done | {time.time() - t0:.0f}s")
