# Figures of the final model DualPFM-ISE (`ens_w7`)

The figures in [docs/figures/ens_w7/](../../../docs/figures/ens_w7/) come from these scripts. They read only saved files and run no model. The figures are in English and name the models by what each step adds, not by their internal names:

| In the figures | Internal name |
|---|---|
| Dual PFM (2 base models) | `ens_w4` |
| + In Situ Expert + In situ filter; "previous step", "no windows" | `ens_w6` (with the filter) |
| DualPFM-ISE (+ windows at 2 scales) | `ens_w7` |

| Script | Writes (into `docs/figures/ens_w7/` unless another folder is given) | Reads |
|---|---|---|
| `arch_visual.py` | `architecture.svg` and `.png` (architecture with real images, in the main README); with `--us`, `architecture_us.png` (the same with the spelling "tumor", in the report) | `inputs/roi_0153_he.jpg` (H&E image of Validation ROI `roi_0153`, 800 px wide) and `../out/rois_validation/pred/ens_w7/roi_0153.png` (saved prediction). The probability maps were not kept, so the tumour map and the In situ share map are drawn from the final mask. The PNG needs Chrome or Edge |
| `arch_ens_w7.py` | `00_architecture.svg` and `.png` (architecture as boxes, with all settings and scores) | nothing; the numbers are in the script. Needs `resvg-py` for the PNG; the font is Segoe UI (any sans-serif font works) |
| `make_figs.py` | `01_iou_val_test.png` (IoU bars, Validation and Test), `02_confusion_matrix.png`, `03_confusion_change_vs_ens_w6.png` (change of the confusion matrix against the previous step), `04_gallery_validation.jpg` and `05_gallery_test.jpg` (whole-ROI galleries); `numbers.json` next to the script | `inputs/<split>/`: `<model>_metrics.json` (`scripts/ensemble.py apply`), `summary.csv` (`scripts/stitch_rois.py`, `ens_w7` run) and `summary_w6.csv` (12/19 `ens_w6` run); `../eval_<split>_vs_ens_w6.json` (`scripts/evaluate.py`); `roi_figs/<split>/<roi_id>.jpg` |
| `make_failures.py` | `06_failures_test.jpg` (the two Test ROIs with the most wrong pixels, for the report) | `../out/rois_test/summary.csv`; `roi_figs/test/<roi_id>.jpg` |

`roi_figs/` is not in git (56 MB). It is the `figures/` folder that `scripts/stitch_rois.py` writes with the predictions `ens_w7`, `ens_w6` and `control_sd42`, in that order (see `results/final_w7/run_final_w7.sh`). The gallery uses the panels image, ground truth, `ens_w7`, `ens_w6` and the error map of `ens_w7`. Point `--roi-figs` at it if it is somewhere else.

```bash
pip install matplotlib pillow resvg-py
python make_figs.py [--out DIR] [--roi-figs DIR]
python arch_ens_w7.py [DIR]
python arch_visual.py [--us] [DIR]
```
