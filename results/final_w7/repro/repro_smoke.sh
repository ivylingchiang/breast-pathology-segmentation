#!/bin/bash
# Clean copy of the repo (git HEAD + the new slide512ms mode) in ~/repro_w7/repo; data and weights are symlinks (read only).
set -e
R=~/repro_w7/repo
mkdir -p $R && tar -xzf ~/repro_w7/repro.tgz -C $R
ln -sfn ~/ML2026-Pathology-Segmentation/data $R/data
ln -sfn ~/ML2026-Pathology-Segmentation/weights $R/weights
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
cd $R
for r in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43; do
  $PY scripts/predict.py --run $r --ckpt final --split validation --mode slide512ms --limit 30 --save-probs --out-root ~/repro_w7/smoke
done
$PY - <<'PY'
import json, numpy as np, pandas as pd
from pathlib import Path
H = Path.home()
D = H / "ML2026-Pathology-Segmentation/data/TIGER_4class_student"
ids = [l.strip() for l in open(D / "splits/validation.txt") if l.strip()] if (D / "splits/validation.txt").exists() else None
res = {}
for r in ["w_uni2h_e6_lr5e-05_base_sd43", "w_hopt0_e6_lr5e-05_base_sd43"]:
    new = np.load(H / f"repro_w7/smoke/{r}/probs_validation_slide512ms.npy", mmap_mode="r")
    ref = np.load(H / f"slide_ens/{r}_slide512ms.npy", mmap_mode="r")
    done = np.where(new.reshape(len(new), -1).max(1) > 0)[0]
    d = np.abs(new[done].astype(int) - ref[done].astype(int))
    res[r] = {"patches": int(len(done)), "max_abs_diff": int(d.max()), "mean_abs_diff": float(d.mean()),
              "identical": bool((d == 0).all())}
print(json.dumps(res, indent=1))
(H / "repro_w7/smoke.json").write_text(json.dumps(res, indent=1))
PY
