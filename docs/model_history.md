# Model history, Test runs and lessons (weeks 0–7)

The final model `ens_w7` is called **DualPFM-ISE** in the README and the report. This page keeps the week-by-week record that the README summarises: every model that was the final model at some point, every Test run, what we learned, and the headline result of each branch. The full write-up, with every decision and its numbers, is [results.md](results.md); the files behind it are in [results/](../results/).

Numbers are on Validation (29 patients) unless marked Test. **Test was run on 2026-12-16** for `ens_w4` and the control, **on 2026-12-18** for `ens_w6`, the model chosen on Validation after week 6, **on 2026-12-19** for `ens_w6` with the In situ filter, and **on 2026-12-20** for `ens_w7`, the model chosen on Validation after week 7 (see [Test result](#test-runs-2026-12-16-to-2026-12-20) below). Full write-up, with every decision and its numbers: [docs/results.md](results.md). The files behind it (metrics, decisions, run configs, ensemble specs) are in [results/](../results/).

## Progress by week

| Week | Model | Runs | mIoU | IoU In situ |
|---|---|---|--:|--:|
| 0 | B3 SegFormer MiT-B2 baseline (MPS) | 1 seed | 0.483 | 0.141 |
| 1 | Control: B3 recipe on the GPU machine | seeds 42–44 | 0.464 | 0.102 |
| 1–2 | Phikon-v2 + UPerNet, 6 epochs, TTA | 3 seeds | 0.515 | 0.055 |
| 3 | SegFormer MiT-B2 at scale 0.5, sliding window + TTA | 3 seeds | 0.529 | 0.190 |
| 2 | `ens_w2b`: Phikon-v2 + SegFormer, class bias (final until 12/12) | ensemble | 0.582 | 0.193 |
| 4 | UNI2-h + UPerNet, TTA | 3 seeds | 0.592 | 0.192 |
| 4 | H-optimus-0 + UPerNet, TTA | 3 seeds | 0.592 | 0.176 |
| 4 | `ens_w4`: UNI2-h + H-optimus-0 (final 12/12–12/18) | ensemble | 0.625 | 0.227 |
| 5 | Midnight-12k + UPerNet, TTA | 3 seeds | 0.533 | 0.139 |
| 5 | Prov-GigaPath + UPerNet, TTA | 3 seeds | 0.518 | 0.090 |
| 5 | CONCH + UPerNet, TTA | 3 seeds | 0.509 | 0.080 |
| 5 | UNI2-h, 1024 px ROI crops, TTA | 3 seeds | 0.597 | 0.290 |
| 5 | `ens_w5`: `ens_w4` + 2 UNI2-h week-5 runs (report only; ties with `ens_w4`) | ensemble | 0.630 | 0.259 |
| 6 | UNI2-h + In situ vs Invasive loss, TTA | 3 seeds | 0.598 | 0.215 |
| 6 | UNI2-h, 1024 px ROI crops + In situ vs Invasive loss, TTA | 3 seeds | 0.599 | 0.325 |
| 6 | `ens_w6` (12/18): `ens_w4`, with the In situ share from the three 1024 px + loss runs | ensemble | 0.655 | 0.344 |
| 6 | `ens_w6` since 12/19: the same + In situ filter (small or uncertain In situ areas dropped; per-ROI mIoU 0.665 → 0.710) | ensemble | 0.665 | 0.376 |
| 7 | **`ens_w7` (12/20): `ens_w6` with its two base members predicted on overlapping 512 px windows plus a 0.75-scale pass (final)** | ensemble | **0.672** | **0.377** |
| Test | `ens_w4` on Test (12/16) | ensemble | 0.565 | 0.271 |
| Test | `ens_w6` on Test (12/18, without the filter) | ensemble | 0.589 | 0.366 |
| Test | `ens_w6` on Test (12/19, with the filter) | ensemble | 0.595 | 0.384 |
| Test | **`ens_w7` on Test (12/20)** | ensemble | **0.601** | **0.381** |
| Test | Control on Test (12/16) | seeds 42–44 | 0.486 | 0.146 |

Single models are 3-seed means. Ensembles are scored once, and their members were chosen on Validation, so their scores are optimistic.

## The final models in detail

`ens_w7` is `ens_w6` (below) with one change at inference. Its two base members, UNI2-h and H-optimus-0, no longer predict each 512 px patch on its own: they predict overlapping 512 px windows over the whole ROI (stride 256, Gaussian weights, D4 TTA), averaged with a second pass on the ROI scaled to 0.75, as the `exp/segnext-fusion` track does. The three In situ models, the fusion and the In situ filter are unchanged; the In situ models stay on per-patch TTA, because with windows they lose most of TCGA's In situ. On Validation this gains +0.007 over `ens_w6` (+0.001 to +0.020), and chosen on half the patients it stays ahead on the other half in 15 of 20 splits. Test, run once on 2026-12-20: 0.601, against 0.595 for `ens_w6` (+0.006, −0.004 to +0.023). The spec is [results/final_w7/ensemble.json](../results/final_w7/ensemble.json) ([docs/results.md](results.md), Section 15).

![Architecture of ens_w7: two base members on overlapping windows at two scales, three In situ members per patch, subtype fusion and the In situ filter](figures/ens_w7/00_architecture.png)

`ens_w6` is `ens_w4` with a subtype fusion. The two `ens_w4` members decide Other, Normal gland and how much of each pixel is tumour, as before: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (ViT-H/14) and [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (ViT-g/14, 1.1B parameters), each with a UPerNet decoder and the same recipe (6 epochs, encoder LR 5e-5, D4 augmentation, cross-entropy, EMA), 8-way flip/rotation TTA, probabilities averaged, no class bias. Inside the tumour, the share that is In situ comes from three more UNI2-h runs (seeds 42–44). They were trained on 1024 px ROI crops with an extra loss term: a cross-entropy between Invasive and In situ on the pixels labelled one of the two (weight 0.5, In situ weighted ×2; `loss.subtype` in [src/losses.py](../src/losses.py)). Other and Normal gland therefore cannot change; only the split between In situ and Invasive moves. The spec is [results/ensembles/ens_w6/ensemble.json](../results/ensembles/ens_w6/ensemble.json), applied by `scripts/ensemble.py`.

**Since 2026-12-19, `ens_w6` also has an In situ filter.** After the patches of each ROI are stitched, every In situ area smaller than 2000 px, or where the three In situ models' mean In situ share is below 0.8, is relabelled to the best other class. It uses only the predictions and the patch positions, never the source of a patch. On Validation it removes the square In situ false positives: pooled mIoU 0.655 → 0.665, per-ROI mIoU 0.665 → 0.710, In situ lesion F1 0.319 → 0.500, with the same 6 of 9 In situ regions found. It was chosen on Validation only ([docs/results.md](results.md), Section 14.6, A6). Test was then run once for this version, on 2026-12-19: 0.595, against 0.589 for the 12/18 version (+0.005, −0.003 to +0.027), with per-ROI mIoU 0.690 → 0.709 (+0.019, +0.002 to +0.040).

The team's final model was to be decided together with Kevin's `exp/segnext-fusion` v3 ensemble. On Validation, adding v3, or any subset of its 7 members, to the filtered `ens_w6` gives no gain (K1–K3, [docs/results.md](results.md), Sections 14.7 and 14.8), so the pick is our model alone. On Test the two tracks are close: `ens_w7` 0.601, `ens_w6` 0.595, v3 0.596.

| Metric | `ens_w7` Validation | `ens_w7` Test | `ens_w6` Validation | `ens_w6` Test |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.672** (0.57–0.75) | **0.601** (0.48–0.71) | 0.665 (0.56–0.74) | 0.595 (0.47–0.70) |
| IoU Other / Invasive / In situ / Normal gland | 0.820 / 0.706 / 0.377 / 0.785 | 0.832 / 0.710 / 0.381 / 0.481 | 0.816 / 0.703 / 0.376 / 0.765 | 0.830 / 0.706 / 0.384 / 0.460 |
| In situ→Invasive rate (lower is better) | 0.361 | 0.297 | 0.362 | 0.308 |
| In situ regions found / predicted | 6 of 9 / 16 | 15 of 28 / 30 | 6 of 9 / 20 | 15 of 28 / 27 |
| In situ lesion F1 | 0.571 | 0.551 | 0.500 | 0.545 |
| Per-ROI / per-patient mIoU | 0.713 / 0.703 | 0.710 / 0.672 | 0.710 / 0.698 | 0.709 / 0.670 |
| Worst-10% ROI mIoU | 0.378 | 0.290 | 0.375 | 0.311 |
| Boundary F1 (16 px) | 0.584 | 0.514 | 0.574 | 0.509 |
| mIoU by source: TCGA / RUMC / JB | 0.578 / 0.745 / 0.797 | 0.507 / 0.616 / 0.554 | 0.568 / 0.732 / 0.804 | 0.510 / 0.607 / 0.531 |
| Δ mIoU vs `ens_w6` (paired patient bootstrap) | +0.007 (+0.001 to +0.020) | +0.006 (−0.004 to +0.023) | | |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.208 (+0.120 to +0.282)** | **+0.115 (+0.013 to +0.206)** | +0.201 (+0.113 to +0.275) | +0.109 (+0.015 to +0.188) |

- **Chosen on Validation only.** `ens_w7` was picked among 12 combinations of inference modes for the 5 models (and the same 12 without the filter); Test was then run for that pick alone ([docs/results.md](results.md), Sections 15.2 and 15.4). For `ens_w6`, which model set gives the In situ share (three candidates) and how much weight it gets (0.25–1) were chosen among 13 options, `ens_w4` included. Chosen on half the patients and scored on the other half, the pick beat `ens_w4` in 17 of 20 splits (+0.011 ± 0.016). Test was then run for that pick alone ([docs/results.md](results.md), Section 14). The filter was chosen on Validation in the same way, and Test was run once more for the filtered version alone.
- **What the windows change.** The gain of `ens_w7` over `ens_w6` is in Normal gland (Validation 0.765 → 0.785, Test 0.460 → 0.481) and at the Other / Invasive boundary; In situ does not move. On Test JB gains most (0.531 → 0.554); TCGA Normal gland stays the main failure (0.061).
- **The gain is In situ.** In situ IoU rises on every source; on Test (12/18 version, against `ens_w4`), RUMC and JB go from 0.000 to 0.163 and 0.193, and TCGA from 0.336 to 0.417. Against the control on Test, `ens_w6` is the first final model whose mIoU gain has a CI that excludes 0. Against `ens_w4` the gain has a CI that includes 0 on both splits, because In situ comes from few patients.
- **Small In situ false positives, and the filter.** In ROIs with no In situ, the 12/18 version sometimes called a few patches In situ (6 of 39 such ROIs on Validation, 2 of 38 on Test), with square edges because the share is decided per 512 px patch. Per-ROI and per-patient mIoU count In situ with IoU 0 in such a ROI, so they dropped slightly, as did In situ lesion F1. The filter removes most of these areas: predicted In situ regions fall from 43 to 20 on Validation and from 56 to 27 on Test, with the same regions found. On Test it also removes all of JB's In situ (In situ IoU on JB 0.193 → 0.000), while TCGA rises from 0.417 to 0.438 and RUMC from 0.163 to 0.173; Normal gland lesion F1 falls from 0.690 to 0.641.
- Inference runs 5 models: the 2 base members on overlapping windows at two scales, and the 3 In situ models per 512 px patch, all with 8-way flip/rotation TTA.

Figures of `ens_w7` (made by [results/final_w7/figures/](../results/final_w7/figures/) from the saved predictions):

![IoU per class and mIoU of ens_w4, ens_w6 and ens_w7 on Validation and Test](figures/ens_w7/01_iou_val_test.png)

![Confusion matrices of ens_w7 on Validation and Test, row-normalised](figures/ens_w7/02_confusion_matrix.png)

![Pixels that moved between cells of the confusion matrix, ens_w7 minus ens_w6](figures/ens_w7/03_confusion_change_vs_ens_w6.png)

Whole ROIs (image | ground truth | `ens_w7` | `ens_w6` | errors of `ens_w7`): [Validation](figures/ens_w7/04_gallery_validation.jpg) and [Test](figures/ens_w7/05_gallery_test.jpg). Each gallery shows ROIs that improved, a correct In situ, an In situ case that is still missed and a ROI that got worse.

![Test gallery of ens_w7](figures/ens_w7/05_gallery_test.jpg)

![ens_w6 on a TCGA ROI where ens_w4 found no In situ](figures/roi_val_0194_insitu_w6.jpg)

The previous final, `ens_w4` (2026-12-12 to 2026-12-18), is kept in `outputs/final_ens_w4` on the GPU machine. It had replaced `ens_w2b` after two checks: like for like without class bias, +0.070 (+0.010 to +0.131); and with the members re-selected on half the patients and scored on the other half, +0.077 ± 0.046, ahead in 19 of 20 splits ([docs/results.md](results.md), Section 6.3).

## Test runs (2026-12-16 to 2026-12-20)

Test was run on 2026-12-16 for `ens_w4` and the control (3 seeds), on 2026-12-18 for `ens_w6`, chosen on Validation after week 6, on 2026-12-19 for `ens_w6` with the In situ filter, chosen on Validation after the 12/19 ablations, and on 2026-12-20 for `ens_w7`, chosen on Validation after week 7. Nothing was chosen or tuned on Test ([docs/results.md](results.md), Sections 1.1, 14.5 and 15.4; files in [results/test/](../results/test/), [results/w6/](../results/w6/) and [results/final_w7/](../results/final_w7/)).

| Metric (Test) | `ens_w7` (12/20) | `ens_w6` (12/19, with the filter) | `ens_w6` (12/18) | `ens_w4` | Control (3-seed mean) | Δ `ens_w7` − control (95% CI) |
|---|--:|--:|--:|--:|--:|--:|
| **mIoU** | **0.601** (Validation 0.672) | 0.595 (Validation 0.665) | 0.589 (Validation 0.655) | 0.565 (Validation 0.625) | 0.486 (Validation 0.464) | **+0.115 (+0.013 to +0.206)** |
| IoU Other / Invasive / In situ / Normal gland | 0.832 / 0.710 / 0.381 / 0.481 | 0.830 / 0.706 / 0.384 / 0.460 | 0.831 / 0.699 / 0.366 / 0.462 | 0.831 / 0.697 / 0.271 / 0.462 | 0.855 / 0.708 / 0.146 / 0.233 | In situ +0.235 (+0.065 to +0.394) |
| In situ→Invasive rate (lower is better) | 0.297 | 0.308 | 0.295 | 0.476 | 0.582 | −0.286 (−0.374 to −0.024) |
| Per-ROI / per-patient mIoU | 0.710 / 0.672 | 0.709 / 0.670 | 0.690 / 0.653 | 0.698 / 0.655 | 0.632 / 0.599 | +0.078 (+0.033 to +0.119) / +0.073 (+0.021 to +0.118) |
| Boundary F1 (16 px) | 0.514 | 0.509 | 0.496 | 0.516 | 0.366 | +0.148 (+0.048 to +0.222) |
| Tumour Dice | 0.846 | 0.844 | 0.845 | 0.845 | 0.867 | −0.021 (−0.110 to +0.031) |
| mIoU by source: TCGA / RUMC / JB | 0.507 / 0.616 / 0.554 | 0.510 / 0.607 / 0.531 | 0.503 / 0.605 / 0.576 | 0.482 / 0.565 / 0.532 | 0.449 / 0.482 / 0.473 | |

- For `ens_w4`, the pooled-mIoU gain over the control on Test was +0.079 (−0.012 to +0.166), so the evaluation rules did not count it as "better" on the primary metric. For both versions of `ens_w6` and for `ens_w7` the CI excludes 0.
- `ens_w7` against `ens_w6` (12/19) on Test: +0.006 (−0.004 to +0.023), the same size as on Validation (+0.007), with Normal gland +0.021 and In situ −0.002.
- The filter on Test, against the 12/18 version: mIoU +0.005 (−0.003 to +0.027), per-ROI mIoU +0.019 (+0.002 to +0.040). JB's In situ is lost (0.193 → 0.000); this is reported, not tuned away, because the filter was chosen on Validation.
- Normal gland causes most of the drop from Validation, and `ens_w6` does not change it: 0.46 on Test, because of TCGA, where 533k pixels are predicted Normal gland and 47k of them correctly. Test has 29 patients, and In situ appears in only 11 of them. `ens_w7` raises Normal gland to 0.481, mostly on JB; TCGA's Normal gland stays at 0.06.

## What we learned

- **The encoder matters most.** With the recipe unchanged, UNI2-h and H-optimus-0 beat Phikon-v2 by +0.077 mIoU (3 seeds each). Hibou-L (+0.025), Midnight-12k (+0.018, week 5) and Virchow2 (+0.014) gain less, and CONCH (−0.006) and Prov-GigaPath (+0.003, both week 5) do not beat it at all. Size alone does not explain it: the two 1.1B encoders of week 5 score below the 0.68B UNI2-h. The gain is almost all in the rare classes: In situ IoU 0.055 → 0.18–0.19, Normal gland 0.53 → 0.68.
- **No recipe change beat seed noise** for the foundation models. Class-aware sampling, Lovász loss, HED augmentation, adapters, ROI crops, In situ oversampling and longer training never gained more than the threshold (0.0134 for 3-seed means) over the base recipe.
- **Models peak early.** Phikon-v2 runs of 30–45 epochs peaked between epochs 1 and 12, most by epoch 6. With 3 seeds, 6 epochs scored as well as 10 or 15.
- **Context trades classes.** 1024 px context raised In situ IoU but lowered Normal gland IoU. In week 5, 1024 px crops on UNI2-h raised In situ IoU from 0.191 to 0.290 and lowered Normal gland from 0.685 to 0.604 (mIoU +0.006, within noise). For SegFormer, input at half resolution (scale 0.5) with sliding-window inference was the one context change that passed (+0.025).
- **Ensemble choices need an honest check.** `ens_w3` looked better than `ens_w2b` only because its members were chosen on the same patients; with selection redone on other patients its lead disappeared. The final model is now replaced only if it passes that check.
- **In situ needed its own decision (week 6).** `ens_w4` labelled 53% of Validation In situ pixels as Invasive, with In situ IoU 0.010 on TCGA. A loss term that only separates In situ from Invasive, on 1024 px crops, gave the best In situ of any single model (0.325, 3 seeds) but also lost Normal gland (0.580). Used only to split the tumour that `ens_w4` finds, it raised In situ IoU from 0.227 to 0.344 on Validation and from 0.271 to 0.366 on Test, with Normal gland unchanged. A wider view at inference alone, with no retraining, did not help (best +0.002).
- **Overlapping windows help the base members only (week 7).** Predicting the two base members on overlapping 512 px windows plus a 0.75-scale pass, as `exp/segnext-fusion` does, raised Validation mIoU from 0.665 to 0.672, mostly in Normal gland; Test moved the same way (0.595 → 0.601). On the In situ models the same windows cost 0.023–0.040. Stain augmentation at v3's width did not help (−0.003 to −0.008 inside `ens_w6`).
- **What is left.** Normal gland on Test (0.460: false positives on TCGA). The In situ filter removes most of the small square In situ false positives, but on Test it also removes JB's In situ.

![ens_w4 on a RUMC In situ ROI and a JB Normal gland ROI](figures/w4_predictions_good.jpg)

Colours: grey Other, red Invasive, blue In situ, green Normal gland. More examples, including TCGA failures, are in [docs/results.md](results.md), Section 9.

## Results by branch

Each experiment branch is merged into `main`, and its write-up is in [docs/tracks/](tracks/). The numbers are the headline results as each branch reports them. They use different summaries (stable: mean of the last Validation epochs; best: best epoch; pooled: one confusion matrix over the split for the final model), so compare rows with care.

| Track | Branch (git author) | Model and recipe | Validation mIoU | Test mIoU |
|-------|---------------------|------------------|-----------------|-----------|
| [B1 U-Net](tracks/b1_unet.md) | `b1-experiments` (wangyucheng, negyvosiosko, allendd3941) | U-Net R34, class-aware sampling + HED + colour + CE + Dice (`uc2`) | 0.441 ± 0.011 stable, 3 seeds | – |
| [B2 DeepLabV3+](tracks/b2_deeplabv3plus.md) | `b2-experiments` (ChinHan Ku) | DeepLabV3+ R34, M3 HED + colour (`b2_m3_hed`, the recommended recipe) | 0.450 ± 0.021 stable, 3 seeds | – |
| [B3 SegFormer, seed-42 screen](tracks/b3_segformer_seed42.md) | `exp/b3` (hank0528) | SegFormer MiT-B2, M2 + M3: CE + Dice + HED (`b3_m2_m3`) | 0.480 stable, 0.505 best, seed 42 | – |
| [B3 SegFormer, three seeds](tracks/b3_segformer_mods_v2.md) | `exp/b3-mods-v2` (lihaodeng) | SegFormer MiT-B2, M1 + M3 with the B2 recipe (`m1m3_b2recipe`) | 0.487 ± 0.011 stable, 3 seeds | – |
| [SegNeXt fusion v3](tracks/segnext_fusion.md) | `exp/segnext-fusion` (kevin) | Equal-weight ensemble of 7 models (`N_final_v3_ensemble`); code in [experiments/segnext_fusion_v3_20261214/](../experiments/segnext_fusion_v3_20261214/) | 0.628 pooled | 0.596 pooled |
| [SOTA pipeline](results.md) | `results-w4` (ivylingchiang) | UNI2-h + H-optimus-0 ensemble with the In situ share from three 1024 px UNI2-h runs, an In situ filter, and overlapping-window inference for the two base members (`ens_w7`, the model above; `ens_w6`: 0.665 / 0.595; `ens_w4`: 0.625 / 0.565) | 0.672 pooled | 0.601 pooled |
