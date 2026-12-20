# The three README baselines, 3 seeds each (Validation)

The report compares every track with the baselines in the README: B1 U-Net (ResNet-34), B2 DeepLabV3+ (ResNet-34) and B3 SegFormer MiT-B2. Before 2026-12-17 only B3 had 3 seeds: it is the control `t1_sf2_r0_sd42`–`44` used everywhere on this branch. On 2026-12-17, B1 and B2 were retrained the same way with seeds 42–44. This folder holds those runs and one table for all three. Test was not used.

## Setup

- **Recipe.** Each run is the README config plus a seed (`configs/b1_unet_r34.yaml`, `configs/b2_deeplabv3plus_r34.yaml`; B3 used `configs/b3_segformer_mitb2.yaml`): 10 epochs; `best.pt` is the best Validation epoch. This is the recipe of the control. The run configs are in `configs/` (`t1_unet_r0_sd4X`, `t1_dlv3_r0_sd4X`).
- **Prediction.** `plain` (no TTA), Validation, PNGs saved.
- **Score.** `scripts/evaluate.py` on the 9 prediction folders (pooled 4-class mIoU, the full panel), then `digest_baselines.py`: 3-seed means and sd, and a paired patient bootstrap (2000 resamples) on 3-seed means.
- **Code.** The runs used a copy of this branch at 2e6ae8e on the GPU machine (`~/baselines_1217`, data symlinked). `src/` and `scripts/` are identical to that commit, except a docstring in `scripts/predict.py` and an older `scripts/compare.py` (not used here). RTX 5090, fp32.
- **B3.** Not retrained. Its PNGs are the CPU re-predictions of the control's `best.pt` from 2026-12-08 (`~/evalcheck/pred_cpu/t1_sf2_r0_sd4X`), the same ones behind `results/evaluation/control_cpu.json`.
- **Weights.** `best.pt` of the 6 new runs is on the GPU machine (`~/baselines_1217/weights`), not in git and not on Hugging Face.

## Results (Validation, 3 seeds, `best.pt`, `plain`)

| Baseline | mIoU (sd) | Seeds 42 / 43 / 44 | Other | Invasive | In situ | Normal gland | In situ→Invasive | Per-ROI mIoU | Per-patient mIoU |
|---|--:|---|--:|--:|--:|--:|--:|--:|--:|
| B1 U-Net R34 | 0.412 (0.003) | 0.415 / 0.409 / 0.412 | 0.784 | 0.620 | 0.010 | 0.234 | 0.749 | 0.531 | 0.524 |
| B2 DeepLabV3+ R34 | 0.446 (0.006) | 0.450 / 0.450 / 0.439 | 0.776 | 0.581 | 0.099 | 0.329 | 0.600 | 0.537 | 0.531 |
| B3 SegFormer MiT-B2 (control) | **0.464** (0.008) | 0.471 / 0.466 / 0.456 | 0.793 | 0.644 | 0.102 | 0.318 | 0.643 | 0.552 | 0.535 |

mIoU by source (3-seed mean):

| Baseline | TCGA | RUMC | JB |
|---|--:|--:|--:|
| B1 | 0.383 | 0.421 | 0.398 |
| B2 | 0.381 | 0.567 | 0.399 |
| B3 | 0.437 | 0.537 | 0.426 |

Paired differences of 3-seed means (patient bootstrap, 95% CI):

| | Δ mIoU | Δ In situ | Δ Normal gland |
|---|--:|--:|--:|
| B2 − B1 | +0.034 (−0.002 to +0.072) | +0.089 (+0.006 to +0.185) | +0.095 (+0.008 to +0.172) |
| B3 − B2 | +0.018 (−0.003 to +0.049) | +0.003 (−0.034 to +0.045) | −0.011 (−0.070 to +0.083) |
| B3 − B1 | **+0.052 (+0.026 to +0.082)** | +0.092 (+0.004 to +0.187) | +0.084 (+0.032 to +0.185) |

- B3 is the best baseline, but only its gain over B1 has a CI that excludes 0. B1 finds almost no In situ (IoU 0.010; 75% of In situ pixels labelled Invasive).
- B2 has its own baseline in `docs/tracks/b2_tables/` (`b2_base`, 0.433 ± 0.015): same model, trained by the B2 track with fp16 on a Quadro RTX 4000. The B2 modifications are compared with `b2_base`; the 0.446 here is the README recipe on our hardware. The B1 track's 30-epoch `u0` is a different recipe from the 10-epoch B1 here (#5).

`fig_examples.jpg`: two Validation ROIs (TCGA roi_0216 with In situ, RUMC roi_0173 with Normal gland): H&E, ground truth, B1, B2, B3, each from its median-mIoU seed (`fig_examples.json`).

## Files

| File | Contents |
|---|---|
| `run_baselines.sh` | Writes the 6 configs, trains and predicts (as run on 2026-12-17) |
| `run_score.sh` | `evaluate.py` over the 9 folders, then the digest and the figure |
| `configs/` | The 6 run configs |
| `eval_baselines_validation.{json,md}` | `evaluate.py` output: full panel per seed |
| `digest_baselines.py`, `baselines_digest.json`, `digest.txt` | 3-seed means and sd, confusion matrices, by source, paired bootstrap |
| `make_fig.py`, `fig_examples.{jpg,json}` | The example figure |
| `logs/` | `run.log` (timings) and the training, prediction and scoring logs |

The scripts expect the layout of `~/baselines_1217` (a copy of the repository with `outputs/` and `weights/`, and the B3 PNGs under `~/evalcheck/pred_cpu`). From the repository root the same runs are:

```bash
python scripts/train.py --config results/baselines/configs/t1_unet_r0_sd42.yaml
python scripts/predict.py --run t1_unet_r0_sd42 --split validation --mode plain --save-png
# ... the same for t1_unet_r0_sd43/44 and t1_dlv3_r0_sd42-44, then
python scripts/evaluate.py outputs/t1_unet_r0_sd4{2,3,4}/pred_validation_plain \
    outputs/t1_dlv3_r0_sd4{2,3,4}/pred_validation_plain \
    outputs/t1_sf2_r0_sd4{2,3,4}/pred_validation_plain \
    --out results/baselines/eval_baselines_validation.json
```
