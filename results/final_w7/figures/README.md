# Figures of the final model `ens_w7`

The figures in [docs/figures/ens_w7/](../../../docs/figures/ens_w7/) come from these scripts. They read only saved files and run no model.

| Script | Writes | Reads |
|---|---|---|
| `arch_ens_w7.py` | `00_ens_w7_架構圖.svg/.png` (architecture) | nothing; numbers are in the script. Needs `resvg-py` for the PNG and the Microsoft JhengHei font |
| `make_figs.py` | `01` IoU bars (Validation and Test), `02` confusion matrices, `03` change of the confusion matrix against `ens_w6`, `04`/`05` whole-ROI galleries, `numbers.json` | `inputs/<split>/`: `<model>_metrics.json` (`scripts/ensemble.py apply`), `summary.csv` (`scripts/stitch_rois.py`, `ens_w7` run) and `summary_w6.csv` (12/19 `ens_w6` run); `../eval_<split>_vs_ens_w6.json` (`scripts/evaluate.py`); `roi_figs/<split>/<roi_id>.jpg` |

`roi_figs/` is not in git (56 MB). It is the `figures/` folder that `scripts/stitch_rois.py` writes with the predictions `ens_w7`, `ens_w6` and `control_sd42`, in that order (see `results/final_w7/run_final_w7.sh`). The gallery uses panels image, ground truth, `ens_w7`, `ens_w6` and the error map of `ens_w7`.

```bash
pip install matplotlib pillow resvg-py
python make_figs.py
python arch_ens_w7.py
```
