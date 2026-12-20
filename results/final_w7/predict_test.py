"""ens_w7 = filtered ens_w6 with its two base members (U43, H43) inferred by slide512ms.

slide512ms = overlapping 512 px windows (stride 256, Gaussian weights, D4 TTA) over the whole ROI, averaged with
the same pass at scale 0.75 (exp/segnext-fusion's tta_slide_ms). Chosen on Validation only (~/slide_ens/score.md:
0.6722 vs 0.6652, CI +0.001..+0.020; split-half +0.0043, ahead 15/20). Reuses ~/slide_check/slide_check.py.

Run from the live repo root on the 5090 (HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1):
  .venv/bin/python ~/final_w7/predict_test.py check   # first 2 Validation ROIs again, must equal ~/slide_ens/*.npy
  .venv/bin/python ~/final_w7/predict_test.py test    # all of Test -> ~/final_w7/test/<run>_slide512ms.npy
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HOME = Path.home()
sys.path.insert(0, str(HOME / "slide_check"))
import slide_check as SC  # noqa: E402

OUT = HOME / "final_w7"
RUNS = {"U43": "w_uni2h_e6_lr5e-05_base_sd43", "H43": "w_hopt0_e6_lr5e-05_base_sd43"}


def check(device):
    SC.SPLIT = "validation"
    res = {}
    for key, run in RUNS.items():
        model, out, done = SC.predict_member(run, device, smoke=True)
        ref = np.load(HOME / "slide_ens" / f"{run}_slide512ms.npy", mmap_mode="r")
        d = np.abs(out["slide512ms"][done].astype(np.int16) - ref[done].astype(np.int16))
        res[key] = {"patches": len(done), "max_abs_diff": int(d.max()), "mean_abs_diff": float(d.mean())}
        SC.log(f"{key} slide512ms vs ~/slide_ens: {res[key]}")
        del model
        torch.cuda.empty_cache()
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    if not all(r["mean_abs_diff"] <= 0.05 and r["max_abs_diff"] <= 2 for r in res.values()):
        sys.exit(f"CHECK FAILED: {res}")
    SC.log("CHECK OK")


def test(device):
    SC.SPLIT = "test"
    (OUT / "test").mkdir(exist_ok=True)
    for key, run in RUNS.items():
        model, out, done = SC.predict_member(run, device, smoke=False)
        arr = out["slide512ms"]
        if len(done) != len(arr) or len(set(done)) != len(arr):
            sys.exit(f"{run}: {len(set(done))} of {len(arr)} Test patches predicted")
        np.save(OUT / "test" / f"{run}_slide512ms.npy", arr)
        SC.log(f"saved test/{run}_slide512ms.npy {arr.shape}")
        del model, out
        torch.cuda.empty_cache()
    SC.log("TEST DONE")


if __name__ == "__main__":
    cmd = sys.argv[1]
    dev = torch.device("cuda")
    {"check": check, "test": test}[cmd](dev)
