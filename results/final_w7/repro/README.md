# Reproduction check of `ens_w7` (2026-12-20)

Goal: show that the commands in the README section "Reproduce the final model" rebuild `ens_w7` from its five weight files, with no saved probabilities.

Setup: a clean copy of the repository (`git archive` of the commit, plus the new `slide512ms` mode) in a new folder on the GPU machine. `data/` and `weights/` were symlinks to the existing ones (read only); `outputs/` started empty. Same Python environment as the original runs (`results/env/pip_freeze_5090.txt`), one RTX 5090.

| Step | Script | Result |
|---|---|---|
| Smoke check | `repro_smoke.sh`: `scripts/predict.py --mode slide512ms --limit 30` for both base members (2 ROIs, 29 patches each), compared with the probabilities that made `ens_w7` (`~/slide_ens/<run>_slide512ms.npy`) | Identical: max \|Δ\| 0 for both members (`smoke.json`, `smoke.log`) |
| Full Validation run | `repro_full.sh`: `scripts/ensemble.py apply --ensemble results/final_w7/ensemble.json --split validation --out outputs/final_w7`, which predicts all 5 members from `final.pt`; then `stitch_rois.py` and `evaluate.py` | mIoU 0.6722281649895201, the same confusion matrix, the same In situ filter result (59 of 76 areas dropped, 800,871 px), and **764 of 764 PNGs byte-identical** to `results/final_w7/out/pred_validation/` (`full_check.json`, `full.log`). Stitching: 46 ROIs, no problems (`stitch_check_validation.json`); full panel in `evaluation_validation.md` |

Time: 33 min for the whole Validation split (764 patches, 46 ROIs) and all five members, model loading included. Most of it is the two base members with `slide512ms`: on Test they took 656 s (UNI2-h) and about 1030 s (H-optimus-0) (`../run.log`, seconds 0–656 and 656–1683).

Test was not run again: the Test predictions in `results/final_w7/out/pred_test/` were made on 2026-12-20 by the same window code (`results/final_w7/predict_test.py`, which calls `results/slide_check/slide_check.py`), now `src/infer.py:predict_slide_ms`.
