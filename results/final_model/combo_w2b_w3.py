"""Weighted combination of ens_w2b and ens_w3 on Validation (12/8; reads the live outputs, writes only to ~/evalcheck).

P = a * P_w2b + (1 - a) * P_w3, each P the mean of its members' uint8 probabilities (as scripts/ensemble.py).
a = 1/3 is the equal-weight union of the 6 members; a = 1 is w2b, a = 0 is w3.
1. Full Validation: pooled mIoU for a = 0, 0.1, ..., 1, without bias and with w2b's bias.
2. Honest check, 20 patient halves (seed 0, as ensemble.py): every tuned choice (a, class bias) is made on one
   half and scored on the other.
3. PNGs of chosen variants -> ~/evalcheck/pred_combo/<name>/pred_validation, for scripts/evaluate.py.
Run from ~/ML2026-Pathology-Segmentation:  .venv/bin/python ~/evalcheck/combo_w2b_w3.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ensemble import DATA_ROOT, SUB, decide, fit_bias, miou_from  # noqa: E402
from src.data import PatchDataset  # noqa: E402
from src.infer import load_masks, write_pngs  # noqa: E402

OUT = ROOT / "outputs"
EVAL = Path.home() / "evalcheck"
GRID = [round(x, 2) for x in np.arange(0, 1.001, 0.1)] + [round(1 / 3, 4)]
ZERO = np.zeros(4, dtype=np.float32)
t0 = time.time()


def mean_probs(name, sub):
    spec = json.loads((OUT / name / "ensemble.json").read_text())
    acc = None
    for m in spec["members"]:
        p = np.load(OUT / m["run"] / f"probs_validation_{m['mode']}.npy", mmap_mode="r")
        x = np.asarray(p[:, :, ::sub, ::sub] if sub > 1 else p, dtype=np.float32)
        acc = x if acc is None else acc + x
    return acc / len(spec["members"]), np.array(spec["bias"], dtype=np.float32)


def logp(pb, pw, a):
    return np.log((a * pb + (1 - a) * pw) / 255.0 + 1e-6)


masks_full, _ = load_masks(DATA_ROOT, "validation")
masks_full = np.asarray(masks_full)

# 1. Full Validation.
pb, bias_b = mean_probs("ens_w2b", 1)
pw, bias_w = mean_probs("ens_w3", 1)
print("w2b bias", bias_b.tolist(), "| w3 bias", bias_w.tolist())
full = {}
for a in GRID:
    lp = logp(pb, pw, a)
    full[a] = (miou_from(decide(lp, ZERO), masks_full), miou_from(decide(lp, bias_b), masks_full))
    print(f"a={a:<6} no bias {full[a][0]:.4f} | w2b bias {full[a][1]:.4f}", flush=True)
del lp

# 2. Honest check on subsampled pixels.
pbs, _ = mean_probs("ens_w2b", SUB)
pws, _ = mean_probs("ens_w3", SUB)
ms = masks_full[:, ::SUB, ::SUB]
lps = {a: logp(pbs, pws, a) for a in GRID}
ds = PatchDataset(DATA_ROOT, "validation")
patients = np.array(ds.patients)
uniq = np.array(sorted(set(ds.patients)))
rng = np.random.default_rng(0)
rows = []
for r in range(20):
    half = rng.permutation(uniq)[: len(uniq) // 2]
    A = np.isin(patients, half)
    B = ~A
    sA = {a: miou_from(decide(lps[a][A], ZERO), ms[A]) for a in GRID}
    a_star = max(sA, key=sA.get)
    b_star, _ = fit_bias(lps[a_star][A], ms[A])
    b_w2b, _ = fit_bias(lps[1.0][A], ms[A])
    score = lambda a, b: miou_from(decide(lps[a][B], b), ms[B])  # noqa: E731
    rows.append({
        "a_star": a_star, "b_star": b_star.tolist(),
        "w2b_published": score(1.0, bias_b),     # bias fitted on all of Validation (optimistic here)
        "w2b_honest": score(1.0, b_w2b),         # its bias refitted on half A
        "w2b_nobias": score(1.0, ZERO),
        "w3": score(0.0, ZERO),
        "union_1/3": score(round(1 / 3, 4), ZERO),
        "half_0.5": score(0.5, ZERO),
        "tuned_a": score(a_star, ZERO),
        "tuned_a_bias": score(a_star, b_star),
    })
    print(f"half {r}: a*={a_star} " + " ".join(f"{k} {v:.4f}" for k, v in rows[-1].items() if isinstance(v, float)),
          flush=True)

keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
print("\nheld-out half, mean over 20 (and paired difference vs w2b_published / vs w3):")
for k in keys:
    v = np.array([r[k] for r in rows])
    d1 = v - np.array([r["w2b_published"] for r in rows])
    d2 = v - np.array([r["w3"] for r in rows])
    print(f"  {k:14} {v.mean():.4f} | vs w2b_pub {d1.mean():+.4f} ± {d1.std():.4f} (wins {int((d1 > 0).sum())}/20)"
          f" | vs w3 {d2.mean():+.4f} ± {d2.std():.4f} (wins {int((d2 > 0).sum())}/20)")
print("a* picked:", sorted(r["a_star"] for r in rows))

# 3. PNGs for evaluate.py: the untuned union and 50/50, and the best a on full Validation (no bias).
a_best = max((a for a in GRID), key=lambda a: full[a][0])
variants = {"union6": (round(1 / 3, 4), ZERO), "half50": (0.5, ZERO), f"best_a{a_best}": (a_best, ZERO)}
for name, (a, b) in variants.items():
    pred = np.zeros(masks_full.shape, dtype=np.uint8)
    for i in range(0, len(pred), 64):
        pred[i:i + 64] = decide(logp(pb[i:i + 64], pw[i:i + 64], a), b)
    write_pngs(pred, DATA_ROOT, "validation", EVAL / "pred_combo" / name / "pred_validation")
    print(f"wrote {name}: a={a}, mIoU {miou_from(pred, masks_full):.4f}", flush=True)
json.dump({"full": {str(k): v for k, v in full.items()}, "honest": rows, "variants": list(variants)},
          open(EVAL / "results" / "combo_w2b_w3.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f}s")
