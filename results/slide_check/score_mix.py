"""Extra Validation comparisons vs ens_w4 (ens tta) from the saved probabilities. CPU only."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / "slide_check"))
import slide_check as S  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.infer import load_masks  # noqa: E402
import ensemble as E  # noqa: E402

masks, ds = load_masks(E.DATA_ROOT, "validation")
patients, sources = np.asarray(ds.patients), np.asarray(ds.sources)
U, H = S.RUNS["U"], S.RUNS["H"]
def load(run, mode):
    f = S.ROOT / "outputs" / run / "probs_validation_tta.npy" if mode == "tta" else S.OUT / f"{run}_{mode}.npy"
    return np.load(f, mmap_mode="r")
P = {("U", m): load(U, m) for m in ("tta", "slide512ms")}
P.update({("H", m): load(H, m) for m in ("tta", "slide512ms")})
def cms(keys):
    out = np.zeros((len(patients), 512, 512), np.uint8)
    for i in range(0, len(out), 32):
        acc = sum(P[k][i:i + 32].astype(np.float32) for k in keys) / len(keys)
        out[i:i + 32] = np.round(acc).astype(np.uint8).argmax(1)
    return ev.per_patch_cm(out, masks)
ref = cms([("U", "tta"), ("H", "tta")])
keys = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3"]
res = {}
for name, k in {"U slide512ms alone": [("U", "slide512ms")],
                "U slide512ms + H tta": [("U", "slide512ms"), ("H", "tta")],
                "U tta + U slide512ms + H tta": [("U", "tta"), ("U", "slide512ms"), ("H", "tta")]}.items():
    c = cms(k)
    d = ev.paired_bootstrap(c, [ref], patients, keys, n_boot=2000, seed=0)
    p = ev.panel_from_cm(c.sum(0))
    src = {s: round(ev.panel_from_cm(c[sources == s].sum(0))["IoU_2"], 3) for s in sorted(set(sources))}
    res[name] = {"mIoU": p["mIoU"], "IoU": [p[f"IoU_{i}"] for i in range(4)], "insitu_by_source": src,
                 "delta_vs_ens_w4": {k2: {"delta": d[k2]["delta"], "ci95": d[k2]["ci95"]} for k2 in keys}}
    dd = res[name]["delta_vs_ens_w4"]
    print(f"{name:30s} mIoU {p['mIoU']:.4f}  IoU " + " ".join(f"{v:.3f}" for v in res[name]["IoU"])
          + f"  IS by source {src}  dmIoU {dd['mIoU']['delta']:+.4f} ({dd['mIoU']['ci95'][0]:+.4f} to {dd['mIoU']['ci95'][1]:+.4f})"
          + f"  dIS {dd['IoU_2']['delta']:+.3f} ({dd['IoU_2']['ci95'][0]:+.3f} to {dd['IoU_2']['ci95'][1]:+.3f})"
          + f"  dNor {dd['IoU_3']['delta']:+.3f} ({dd['IoU_3']['ci95'][0]:+.3f} to {dd['IoU_3']['ci95'][1]:+.3f})", flush=True)
(S.OUT / "mix_results.json").write_text(json.dumps(res, indent=1))
