"""Week 6: Test score of the Validation-selected fusion (nothing is chosen here; CPU, read-only).

Candidate fixed on Validation (~/w6/fuse_results.md): ens_w4 (U + H, tta) decides Other, Normal gland and
the tumour amount; the mean of the 3 c1024 + subtype-loss seeds decides the In situ share, a = 1.
ens_w4 is rebuilt from the same Test probs and must reproduce outputs/final/metrics_test.json (12/16).
Also scores the same candidate on Validation, so both splits come from one script.
Run from the live repo root: .venv/bin/python ~/w6/fuse_test_w6.py  (writes ~/w6/test_results.{json,md})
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

W6 = Path.home() / "w6"
CHUNK, A = 32, 1.0
U, H = "w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"
NEW = [f"w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd{s}" for s in (42, 43, 44)]
ROOTS = {"validation": ROOT / "outputs", "test": W6 / "test_outputs"}
KEYS = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "mDice", "pixel_acc"]
t0 = time.time()


def score(split):
    P = {r: np.load(ROOTS[split] / r / f"probs_{split}_tta.npy", mmap_mode="r") for r in [U, H] + NEW}
    masks, ds = load_masks(E.DATA_ROOT, split)
    patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
    n = len(patients)
    assert all(len(p) == n for p in P.values()), {k: len(v) for k, v in P.items()}
    preds = {"ens_w4": np.zeros((n, 512, 512), np.uint8), "fusion": np.zeros((n, 512, 512), np.uint8)}
    for i in range(0, n, CHUNK):
        p = sum(P[r][i:i + CHUNK].astype(np.float32) for r in (U, H)) / 2
        preds["ens_w4"][i:i + CHUNK] = np.round(p).astype(np.uint8).argmax(1)
        q = sum(P[r][i:i + CHUNK].astype(np.float32) for r in NEW) / len(NEW)
        tum = p[:, 1] + p[:, 2]
        r = (1 - A) * p[:, 2] / np.maximum(tum, 1e-6) + A * q[:, 2] / np.maximum(q[:, 1] + q[:, 2], 1e-6)
        p[:, 1], p[:, 2] = tum * (1 - r), tum * r
        preds["fusion"][i:i + CHUNK] = np.round(p).astype(np.uint8).argmax(1)
    out = {}
    cms = {k: ev.per_patch_cm(v, masks) for k, v in preds.items()}
    for k, c in cms.items():
        cm = c.sum(0)
        row = {m: float(v) for m, v in ev.panel_from_cm(cm).items() if m in KEYS}
        row["confusion_matrix"] = cm.tolist()
        row["insitu_as_invasive"] = float(cm[2, 1] / max(cm[2].sum(), 1))
        row["ci95"] = ev.bootstrap_ci(c, patients, ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"])
        row["per_source"] = {s: {m: float(v) for m, v in ev.panel_from_cm(c[sources == s].sum(0)).items()
                                 if m in ("mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3")} for s in sorted(set(sources))}
        out[k] = row
    d = ev.paired_bootstrap(cms["fusion"], [cms["ens_w4"]], patients, KEYS[:5], n_boot=2000, seed=0)
    out["delta_fusion_minus_ens_w4"] = d
    out["n_patches"], out["n_patients"] = int(n), int(len(set(patients.tolist())))
    print(f"{split}: ens_w4 {out['ens_w4']['mIoU']:.4f}  fusion {out['fusion']['mIoU']:.4f} | {time.time() - t0:.0f}s", flush=True)
    return out


res = {s: score(s) for s in ("validation", "test")}
ref = json.load(open(ROOT / "outputs/final/metrics_test.json"))
ref_m = ref.get("mIoU", ref.get("metrics", {}).get("mIoU"))
res["check_ens_w4_test_vs_1216"] = {"rebuilt": res["test"]["ens_w4"]["mIoU"], "outputs_final_metrics_test": ref_m}
(W6 / "test_results.json").write_text(json.dumps(res, indent=1))
N = ["Other", "Invasive", "In situ", "Normal"]
L = ["# Validation-selected fusion on Test (ens_w4 + In situ share from 3 c1024 + subtype-loss seeds, a = 1)", "",
     f"ens_w4 rebuilt on Test: {res['test']['ens_w4']['mIoU']:.4f} (outputs/final/metrics_test.json, 12/16: {ref_m})", "",
     "| Split | Model | mIoU (95% CI) | " + " | ".join(N) + " | IS→Inv | JB mIoU | RUMC mIoU | TCGA mIoU | TCGA In situ |",
     "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
for s in ("validation", "test"):
    for k in ("ens_w4", "fusion"):
        r = res[s][k]
        ps = r["per_source"]
        L.append(f"| {s} | {k} | {r['mIoU']:.4f} ({r['ci95']['mIoU'][0]:.3f}–{r['ci95']['mIoU'][1]:.3f}) | "
                 + " | ".join(f"{r[f'IoU_{c}']:.3f}" for c in range(4)) + f" | {r['insitu_as_invasive']:.3f} | "
                 + " | ".join(f"{ps[x]['mIoU']:.3f}" for x in ("JB", "RUMC", "TCGA")) + f" | {ps['TCGA']['IoU_2']:.3f} |")
L += ["", "Paired patient bootstrap, fusion − ens_w4 (2000 resamples):", ""]
for s in ("validation", "test"):
    d = res[s]["delta_fusion_minus_ens_w4"]
    L.append(f"- {s}: " + ", ".join(f"{k} {d[k]['delta']:+.4f} ({d[k]['ci95'][0]:+.4f} to {d[k]['ci95'][1]:+.4f}, "
                                    f"P(no gain) {d[k]['frac_not_gain']:.3f})" for k in KEYS[:5]))
(W6 / "test_results.md").write_text("\n".join(L) + "\n")
print("written", time.time() - t0)
