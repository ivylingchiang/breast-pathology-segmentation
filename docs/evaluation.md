# Evaluation protocol

This file defines how we score models and how we compare them. It answers four questions:

1. Which metric decides, and why (Section 2).
2. Where that metric can mislead us, and which metrics catch it (Sections 3–4).
3. When a difference between two models counts as real (Section 5.3).
4. The step-by-step rule for calling one model better, and where the pipeline applies it (Section 5.4).

Formulas, units and output keys of every metric are listed in Section 8.

Code: [src/evaluation.py](../src/evaluation.py) (metrics), [scripts/evaluate.py](../scripts/evaluate.py) (command line), [scripts/check_metrics.py](../scripts/check_metrics.py) (sanity checks on synthetic cases).

## 1. What the evaluation has to cover

The course asks us to choose our own metrics and explain the choice and the computation (slides p. 10 and p. 12), to report per-class results on Validation and Test, to compare a baseline with at least two modifications, and to analyse full ROIs. Test is for the final evaluation only.

Properties of the task that drive the choice of metrics (see [background.md](background.md#key-challenges), Key challenges):

| Property | Consequence for evaluation |
|---|---|
| Severe class imbalance: Other 62.9%, Invasive 33.0%, In situ 3.3%, Normal gland 0.8% of valid pixels (C1) | A pixel-weighted score is decided by Other and Invasive. The rare classes need equal weight. |
| In situ vs. Invasive is the hard, clinically meaningful distinction (C2) | We need to see that confusion on its own, not only folded into one number. |
| Rare classes come from few patients and regions. Validation has 10 In situ regions (7 patients) and 29 Normal gland regions. One Test ROI holds 38% of the In situ pixels (C4). | Pooled scores are dominated by a few large regions. Intervals and per-ROI views are required. |
| Three sources with different stain and class mix; TCGA is 73% of patches (C3) | Per-source scores. |
| Coarse polygon annotations (C6) | Exact boundary agreement is not achievable; boundary metrics need a tolerance. |
| Pixels labelled 255 are outside the ROI or padding (C5) | Excluded from every metric. |

## 2. Primary metric: mIoU pooled over the split

For each class *c*, true positives, false positives and false negatives are summed over every valid pixel of the split (one confusion matrix), and

IoU_c = TP_c / (TP_c + FP_c + FN_c),  mIoU = mean over the 4 classes.

Why this metric:

- **Equal weight per class.** In situ and Normal gland count as much as Other, which matches the goal of the task. Pixel accuracy does not: our final ensemble has 85.5% pixel accuracy with an In situ IoU of only 0.19.
- **Pooled, not averaged per patch.** Most patches lack the rare classes (only 271 of 3,583 training patches contain In situ). A per-patch average must decide how to score a class that is absent, and that choice alone moves our ensemble's score from 0.58 to 0.83 (absent class = 1, the HW2 Kaggle convention). Pooling has no such choice and is stable.
- **Penalises both error directions.** Unlike recall or balanced accuracy, IoU cannot be raised by predicting a rare class everywhere.
- **Standard.** It is the usual semantic-segmentation score, and the TIGER challenge scores tissue segmentation with per-class Dice, which orders models the same way per class (Dice = 2 IoU / (1 + IoU)).

## 3. What mIoU rewards, and where it misleads

| Blind spot of pooled mIoU | Example in our data | Complementary metric |
|---|---|---|
| Within a class, every pixel counts the same, so large regions and large ROIs dominate. | Getting the one large In situ ROI right can hide that most In situ regions are missed. | Per-ROI and per-patient mIoU, worst-10% ROI mIoU |
| A small missed region costs few pixels. | Missing a whole median-size Normal gland region (about 5,300 px) lowers IoU_3 by about 0.004. | Lesion-level recall, precision and F1 for In situ and Normal gland |
| One number hides the type of error. | "Tumour found but called Invasive" and "tumour missed" lower IoU_2 equally. | Confusion matrix; In situ→Invasive rate; tumour-vs-rest Dice; 3-class mIoU |
| IoU does not show the direction of the error. | The ensemble's class bias trades precision for recall per class. | Per-class precision and recall |
| Interior pixels outnumber boundary pixels, so boundary quality barely moves IoU (Cheng et al. 2021). | Blobby or ragged outlines with the same area score the same. | Boundary F1 within a tolerance |
| Pooled over sources. | TCGA is 73% of patches; Normal gland is mostly RUMC and JB. | Per-source mIoU |
| A point estimate from few patients. | Validation In situ comes from 7 patients; bootstrap CI of the ensemble's mIoU is 0.49–0.65. | Patient bootstrap CI; paired bootstrap for differences |

## 4. Survey of metric families and what we use

| Family | Examples | What it measures | Weak spots | Our use |
|---|---|---|---|---|
| Pooled overlap | IoU, Dice per class; mIoU, mDice | Pixel overlap per class | Large regions dominate; blind to small misses and boundaries. Dice and IoU rank models identically per class. | **mIoU is primary.** Per-class IoU secondary. mDice reported for comparability only. |
| Frequency-weighted overlap | fwIoU | Overlap weighted by class frequency | Brings back the majority-class dominance mIoU removes | Not used |
| Global agreement | Pixel accuracy, Cohen's kappa, MCC | Share of correct pixels; agreement beyond chance | Pixel-weighted, so decided by Other and Invasive | Reference only (to compare with other groups' "accuracy") |
| Recall-based | Mean class recall (balanced accuracy) | Sensitivity per class | Ignores false positives; rewarded by over-predicting rare classes | Reference only, always next to precision |
| Per-class precision and recall | PPV, sensitivity | Direction of the error per class | Two numbers per class | Secondary |
| Merged-class views | Tumour-vs-rest Dice, 3-class mIoU (In situ merged into tumour), In situ→Invasive rate | Separates "is there tumour" from "which subtype" | Not the task's own labels | Secondary (error analysis) |
| Per-unit aggregation | Per-image/ROI/patient mIoU, worst-case mIoU (Csurka et al. 2013; Wang et al. 2023) | Each ROI or patient counts once; failures on single cases | Noisy with few units; a stray false-positive pixel in an ROI without that class scores 0 for it | **Complementary**: per-ROI mIoU, worst-10% ROI mIoU, per-patient mIoU |
| Boundary | Boundary F1 (BF), Boundary IoU (Cheng et al. 2021), normalised surface distance (NSD) | Outline agreement within a tolerance | Depends on the tolerance; coarse labels limit it | **Complementary**: BF at 16 px (≈8 µm). NSD stored in the JSON. |
| Distance | Hausdorff distance, HD95 | Worst outline error | One far fragment dominates; undefined when a class is absent from a patch or ROI | Not used |
| Object / lesion level | Lesion-wise recall, precision, F1; panoptic quality | Whether each region is found | Few objects here (10 In situ regions in Validation), so coarse | **Complementary** for In situ and Normal gland |
| Calibration | Expected calibration error, Brier score (Guo et al. 2017) | Whether probabilities match frequencies | We submit hard labels | Not used |
| Uncertainty | Patient bootstrap CI, paired bootstrap, seeds | How much a score or a difference would change with other patients or seeds | Needs the per-patient matrices | **Required** for every reported comparison |

General guidance we follow: choose metrics from the properties of the problem, not by habit, and pair an overlap metric with metrics that cover its blind spots (Maier-Hein et al. 2024; Reinke et al. 2024). Rankings of methods can flip with the metric and with the cases (Maier-Hein et al. 2018), so we report how often the complementary metrics agree with mIoU (Kendall tau in `evaluate.py`).

## 5. The standard

### 5.1 Metric panel

| Role | Metric | Definition |
|---|---|---|
| Primary | **mIoU** (4 classes) | Pooled over the split, 255 excluded (Section 2) |
| Secondary | IoU per class; precision and recall per class; confusion matrix | Pooled |
| Secondary | Tumour Dice; 3-class mIoU; In situ→Invasive rate | Classes merged as {Other, Normal} vs {Invasive, In situ}; {Other}, {Invasive, In situ}, {Normal}; share of true In situ pixels labelled Invasive |
| Complementary | Per-ROI mIoU, worst-10% ROI mIoU, per-patient mIoU | Per unit, a class counts when it appears in truth or prediction (so an ROI with a false alarm scores 0 for that class); mean over units |
| Complementary | Boundary F1 per class, mean over classes | Edge pixels of each class (8-neighbourhood; the edge of the valid area is not a boundary), on ROIs stitched from the patches. Precision = share of predicted edge pixels within 16 px of a true edge, recall the reverse. |
| Complementary | Lesion recall, precision, F1 for In situ and Normal gland | Connected regions (8-connected, ≥ 1,000 px ≈ 240 µm²) on stitched ROIs. A true region is detected when ≥ 50% of it is predicted as its class; a predicted region is correct when ≥ 50% of it is truly that class. Validation has only 9 In situ and 29 Normal gland regions of that size, so also report counts ("2 of 9 found"). |
| Robustness | Per-source mIoU; patient bootstrap 95% CI (1,000 resamples) | Patients are resampled because they are the independent unit. |
| Reference only | Pixel accuracy, kappa, balanced accuracy, mDice | For comparison with other groups. Never used to choose. |

Only mIoU decides. The others explain a result, or flag it when they disagree with mIoU. Formulas and units: Section 8.

### 5.2 Baseline (control)

- **Control = B3 recipe (SegFormer MiT-B2, "Shared setup" in [background.md](background.md#baselines)) trained on the GPU machine with seeds 42, 43 and 44** (runs `t1_sf2_r0_sd42`–`44`). It uses the same code and hardware as every modification. Report mean ± SD over seeds.
- The original B1–B3 runs (Apple MPS, one seed) stay in the architecture table, labelled as such. Their B3 score (0.483) is higher than the 3-seed mean of the same recipe (0.464 at the best epoch, 0.456 stable), which shows the seed noise.

### 5.3 When a difference counts

| Comparison | Score | A difference counts when | Status |
|---|---|---|---|
| Single-change screen (one seed each) | Stable mIoU (mean of the last 20% of evaluations) | Δ ≥ max(0.01, σ) = 0.0164 | Week 1. Report as screening only. |
| Recipe or option (3 seeds each) | 3-seed mean of stable or inference mIoU | Δ ≥ max(0.01, σ√(2/3)) = 0.0134 | Weeks 2–3 (automatic decisions) |
| Final model vs. control | Pooled mIoU on the same patches | Paired patient bootstrap: the 95% CI of Δ excludes 0 | For the report and Test |

σ = 0.0164 is the seed standard deviation of the control's stable mIoU (3 seeds). σ√(2/3) is the standard deviation of the difference between two 3-seed means. With only 3 seeds, σ itself is uncertain, so differences near the threshold are reported as "no clear difference".

To judge the other metrics, use their own seed noise. Pooled over 10 groups of 3 seeds on Validation (the 9 week-2 option groups in Section 7 plus the control), the seed SD and the matching threshold for a difference of 3-seed means (SD·√(2/3)) are:

| Metric | Seed SD | Threshold (3-seed means) |
|---|--:|--:|
| mIoU (inference, TTA) | 0.011 | 0.009 |
| IoU Other / Invasive | 0.005 / 0.012 | 0.004 / 0.010 |
| IoU In situ / Normal gland | 0.021 / 0.026 | 0.017 / 0.021 |
| Tumour Dice | 0.004 | 0.003 |
| In situ→Invasive rate | 0.026 | 0.021 |
| Per-ROI / worst-10% ROI / per-patient mIoU | 0.016 / 0.019 / 0.020 | 0.013 / 0.015 / 0.016 |
| Boundary F1 (16 px) | 0.008 | 0.006 |
| Lesion recall In situ / Normal gland | 0.077 / 0.034 | 0.063 / 0.028 |

The pooled mIoU noise (0.011) is lower than the control's 0.016, so the 0.0134 rule is conservative. With 0.009 instead, none of the week-2 decisions would change.

Other rules:

- **Validation only for choosing.** Every choice, including ensemble members and class biases, uses Validation. Scores of the selected model on Validation are therefore optimistic; the clean comparison is on Test.
- **One rule for picking weights per table.** Say which one: best Validation epoch (B1–B3 and the control's `best.pt`), stable mIoU (week 1), or last epoch (weeks 2–3).
- **Report the complementary metrics for every model in the final comparison.** When one of them moves against mIoU by more than its bootstrap interval, say so in the error analysis.
- **Rare-class claims need their CI.** In situ and Normal gland IoU have wide intervals (In situ 0.02–0.37 for the current ensemble).

### 5.4 Deciding that one model is better

Every "better" in the pipeline and in the report follows these steps. They use the panel (5.1), the control (5.2) and the thresholds (5.3).

1. **Compare like with like.** Use the same split (Validation for every choice), the same patches, the same rule for picking weights, and exclude label 255. If one score already contains a choice made on Validation that the other lacks, remove that choice or use its held-out estimate before comparing. An example is a class bias fitted on Validation itself.
2. **mIoU decides.** Compute Δ = candidate − reference. The reference is the current choice: the base recipe, the current `outputs/final`, or the control.
3. **The difference must exceed the noise for that kind of comparison** (table in 5.3):
   - one seed each: 0.0164, for screening only, to be confirmed with 3 seeds;
   - 3-seed means: 0.0134;
   - final model against the control: the 95% CI of the paired patient bootstrap must exclude 0.
4. **If there is no clear difference, keep the reference or the simpler option.** Concretely:
   - a new option must beat the base recipe by the threshold to replace it;
   - among training lengths within 0.005 of the best, the shortest wins;
   - an ensemble member or a class bias is kept only if it helps.
5. **Check the complementary metrics, but do not let them overturn mIoU.**
   - Compare each metric's Δ with that metric's own threshold (table in 5.3).
   - Check at least these: IoU per class, the In situ→Invasive rate, per-patient mIoU, and lesion recall for In situ and Normal gland, with the counts.
   - In the final comparison, report the whole panel.
   - Boundary and lesion metrics need saved prediction maps, so `RUN:best` sources do not have them.
   - A move against mIoU that is larger than the threshold is a flag: report it in the error analysis as a possible trade-off. Call it a real trade-off only when the paired-bootstrap CI of that metric's Δ also excludes 0.
   - This must-check list is new on 2026-12-08. The automatic decisions in weeks 2–3 used mIoU only.
6. **Every claim of "better" states its uncertainty:** give Δ with its 95% CI or the seed SD. Claims about In situ or Normal gland always give the CI.
7. **Test confirms; it never chooses.** The report calls the final model better than the control only if, on Test, the 95% CI of the paired-bootstrap Δ mIoU excludes 0. If Validation shows a gain and Test does not, report both results as they are.

**Why only one metric decides.** The deciding metric is fixed before the results are seen. Each model has about 30 numbers. Each per-metric threshold in 5.3 is one standard deviation of the difference, so between two equal models a given metric crosses its threshold in one direction by chance about one time in six. If any metric could decide, we would in effect be choosing the metric after seeing the results.

**How strict the thresholds are.** The mIoU rule of 0.0134 is between 1 and 1.5 standard deviations of the difference: 1 SD with the control's σ, about 1.5 SD with the pooled noise of 0.011. So an option that is really no better than the base still passes it about 7–16% of the time. That is acceptable for choosing a recipe, because a wrong choice costs little. Claims in the report use the paired bootstrap instead, whose 95% CI is about 2 SD.

Where the pipeline applies these rules:

| Decision | Candidates | Score | Rule | Code |
|---|---|---|---|---|
| Week 1 screen | One change against the base, 1 seed | Stable mIoU | Δ ≥ max(0.01, σ) = 0.0164 | `plan.py` |
| Week 2 training length | (LR, epochs), 3 seeds | 3-seed mean stable mIoU | The highest; among those within 0.005 of it, the shortest | `plan_w2.py` (`TIE`) |
| Weeks 2–3 recipe options | Option against the base recipe, 3 seeds | 3-seed mean mIoU | Δ ≥ 0.0134, else keep the base | `plan_w2.py` (`_pick`), `plan_w3.py` |
| Ensemble members | Runs × inference modes | Validation mIoU (subsampled) | Greedy: add the candidate that raises mIoU most, while it still raises it; at most 5 members | `ensemble.py build` |
| Class bias | Fitted per-class offsets | Held-out gain over 20 random patient halves | Kept if the mean gain is > 0 | `ensemble.py build` |
| Publishing | New ensemble against the current `outputs/final` | Validation mIoU | Replace unless lower | `runner.py` (`publish`) |
| Final model vs. control | Final model against the 3 control seeds | Pooled mIoU, paired patient bootstrap | 95% CI of Δ excludes 0 | `evaluate.py` |

The week 2–3 planners (`plan_w2.py`, `plan_w3.py`) and the `publish` step of `runner.py` run on the GPU machine and are not in the repository yet.

Weak spots:

- **No noise threshold in three steps.** The ensemble-member, class-bias and publishing steps compare raw Validation mIoU, so they can pick a candidate that is ahead by chance. This is one reason the final model's Validation score is optimistic. It is also why the claim against the control rests on the paired bootstrap and on Test.
- **The week-3 publish step broke step 1.** It compared `ens_w3`, which has no bias, with `ens_w2b`, whose 0.582 includes a bias fitted on Validation itself. Whether to switch `outputs/final` to `ens_w3` is still open.

### 5.5 Test

The Test list (agreed 2026-12-08) has exactly two entries:

| Entry | What | Inference |
|---|---|---|
| Final model | The ensemble published in `outputs/final/ensemble.json` when Test is run (after week 3 ends) | Its members' own modes and the saved class bias |
| Control | `t1_sf2_r0_sd42`, `sd43`, `sd44` (B3 recipe), `best.pt` | Plain, the same as its Validation scores |

1. Wait until no experiment will change `outputs/final` any more. Run nothing else on Test, before or after.
2. Predict each entry once with `--final` (commands in Section 6).
3. Score them together: `scripts/evaluate.py --split test --final`, final model as the source, the 3 control seeds as `--baseline`.
4. Do not change any model, threshold or post-processing after seeing Test. Report the Test numbers as they come out, including any that are worse than on Validation.

Scoring the control on Test is evaluation, not tuning: no choice depends on it. It replaces the earlier rule "run Test only once, on the final model" with "once per model, on this list".

## 6. Commands

```bash
python scripts/check_metrics.py           # synthetic sanity checks, a few seconds

# Validation: final ensemble and one single model against the 3-seed control
python scripts/evaluate.py outputs/final w_pfm_e6_lr5e-05_base_sd42:tta \
    --baseline t1_sf2_r0_sd42:best t1_sf2_r0_sd43:best t1_sf2_r0_sd44:best

# Test: run each line once, when the final model is fixed (Section 5.5)
# 1. Final model -> outputs/final/pred_test/*.png and metrics_test.json
#    (members that use slide modes need ALLOW_ROI_CONTEXT=1)
ALLOW_ROI_CONTEXT=1 python scripts/ensemble.py apply --ensemble outputs/final/ensemble.json --split test --final
# 2. Control, 3 seeds -> outputs/t1_sf2_r0_sd4X/pred_test_plain/*.png
for s in 42 43 44; do
  python scripts/predict.py --run t1_sf2_r0_sd$s --split test --mode plain --final --save-png
done
# 3. Full panel and the paired comparison -> outputs/evaluation_test.json
python scripts/evaluate.py outputs/final --split test --final \
    --baseline outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain \
               outputs/t1_sf2_r0_sd44/pred_test_plain
```

`evaluate.py` prints Markdown tables (pooled metrics with CI; complementary metrics; Δ against the control with paired-bootstrap CI, for the pooled metrics and for the per-ROI, per-patient, boundary and lesion metrics; rank agreement with mIoU) and writes everything to `outputs/evaluation_<split>.json`. A `RUN:best` source uses a training run's per-patch confusion matrices, so it has no boundary or lesion metrics.

## 7. Check on our models (Validation, snapshot of 2026-12-08)

We scored 31 models with the panel: the 9 week-2 option groups (Phikon-v2 recipe, +ROI crops, +1024 px context, +In situ oversampling, +In situ class weight; ConvNeXt recipe, +ROI crops, +1024 px context; SegFormer final; 3 seeds each, TTA), the published ensemble `ens_w2a`, and the 3 control seeds. The numbers will change as week 3 finishes; the conclusions below are what the panel is for.

**Complementary metrics rank models differently from mIoU.** Kendall tau with the mIoU ranking over the 31 models:

| Metric | tau |
|---|--:|
| Balanced accuracy | 0.88 |
| Kappa, 3-class mIoU | 0.78 |
| Pixel accuracy | 0.75 |
| Tumour Dice | 0.72 |
| Boundary F1 | 0.66 |
| Worst-10% ROI mIoU | 0.54 |
| Lesion F1 In situ | 0.52 |
| Per-ROI mIoU | 0.50 |
| Per-patient mIoU | 0.42 |
| Worst class IoU | 0.16 |
| Lesion F1 Normal gland | −0.13 |

Pixel-pooled metrics mostly agree with mIoU. The per-case and per-lesion metrics carry information mIoU does not.

**mIoU hides a trade-off in the 1024 px context option.** Phikon-v2 with ROI crops and 1024 px context against its recipe (3-seed means):

| Metric | Δ | Larger than the seed noise? |
|---|--:|---|
| mIoU | −0.010 | Barely (threshold 0.009); the decision rule (0.0134) calls it no difference |
| IoU In situ | +0.065 | Yes (0.017) |
| In situ→Invasive rate | −0.127 | Yes (0.021) |
| In situ regions found | 3.0 vs 1.3 of 9 | Yes (lesion recall +0.19 vs 0.063) |
| IoU Normal gland | −0.085 | Yes (0.021) |
| Per-patient mIoU | −0.074 | Yes (0.016) |

Context does what HookNet predicts for In situ, but costs Normal gland; the two cancel in mIoU. The same holds for ConvNeXt with context, with smaller effects (IoU In situ +0.020, IoU Normal gland −0.051, mIoU −0.009).

**A pooled IoU gain can come from large regions only.** In situ oversampling (`is50`) raises In situ IoU by 0.058, but finds fewer In situ regions (lesion recall −0.074).

**The final ensemble against the control** (paired patient bootstrap, 3 control seeds averaged):

| Metric | Δ (95% CI) |
|---|--:|
| mIoU | +0.118 (+0.006 to +0.199); P(Δ ≤ 0) = 0.017 |
| IoU In situ | +0.091 (+0.008 to +0.173) |
| IoU Normal gland | +0.317 (−0.071 to +0.608) |
| In situ→Invasive rate | −0.141 (−0.301 to −0.023) |
| Tumour Dice | +0.015 (+0.003 to +0.024) |

Single Phikon-v2 models gain +0.03 to +0.07 mIoU over the control, but every interval includes 0. Their gain comes from Normal gland: the recipe models (no ROI crops) have an In situ IoU 0.04–0.06 below the control's. With 29 Validation patients, only the ensemble's gain is clearly above the patient-level noise, and its Validation score is optimistic because it was selected on Validation.

**Other observations.**

- The ensemble finds only 2 of the 9 In situ regions, although its pooled In situ IoU is 0.19. It finds 21 of 29 Normal gland regions.
- Tumour Dice is 0.81–0.83 for every model, so finding the tumour is nearly solved; the remaining errors are the subtype (In situ vs. Invasive).
- SegFormer predicts Normal gland with high precision and low recall (0.89 and 0.41 for seed 43). Its lesion F1 for Normal gland is the best (0.74), but its Normal gland IoU (0.36–0.39) is among the lowest. This is why lesion F1 for Normal gland does not follow mIoU.
- Boundary F1 depends on the tolerance: 0.17–0.18 at 4 px, 0.42–0.47 at 16 px, 0.57–0.65 at 48 px (3 models). The coarse labels limit it at small tolerances, and model differences are small (seed SD 0.008). It is a complementary metric, not a deciding one.
- Pixel accuracy ranges only from 0.81 to 0.86 over all 31 models, including the control.

## 8. Metric reference: formulas, units and keys

Every metric below is implemented in [src/evaluation.py](../src/evaluation.py) and written by `scripts/evaluate.py` to `outputs/evaluation_<split>.json` under the key given in brackets.

**Notation.**
- Only pixels whose mask is not 255 count.
- $n_{ij}$ is the number of such pixels with true class $i$ and predicted class $j$, summed over all patches of the split: one 4 × 4 confusion matrix. The classes are 0 Other, 1 Invasive, 2 In situ and 3 Normal gland. $N = \sum_{ij} n_{ij}$.
- $TP_c = n_{cc}$, $FP_c = \sum_i n_{ic} - n_{cc}$, $FN_c = \sum_j n_{cj} - n_{cc}$.
- A ratio with a zero denominator is undefined (NaN) and is left out of every mean.

**Units.**
- Every score is a dimensionless fraction from 0 to 1, written with 3 decimals; it is not a percentage. Kappa and Kendall τ run from −1 to 1. Counts, distances and areas say their unit.
- A difference Δ is in the same units: Δ = 0.010 is one hundredth on the 0–1 scale.
- Higher is better unless the bullet says otherwise.
- Image scale: 0.49 µm per pixel.

### 8.1 Pooled pixel metrics (one confusion matrix per split)

- **IoU per class** (`IoU_c`): $\mathrm{IoU}_c = TP_c / (TP_c + FP_c + FN_c)$.
- **mIoU** (`mIoU`), the primary metric: $\frac{1}{4}\sum_c \mathrm{IoU}_c$, over the classes whose IoU is defined. On a whole split all four are defined.
- **Dice per class and mDice** (`Dice_c`, `mDice`): $\mathrm{Dice}_c = 2TP_c / (2TP_c + FP_c + FN_c) = 2\,\mathrm{IoU}_c / (1 + \mathrm{IoU}_c)$, and their mean.
- **Precision and recall per class** (`precision_c`, `recall_c`): $TP_c / (TP_c + FP_c)$ and $TP_c / (TP_c + FN_c)$.
- **Confusion matrix**: $n_{ij}$ in pixels, rows = truth, columns = prediction. The report shows it normalised by row.
- **Worst class IoU** (`min_IoU`): $\min_c \mathrm{IoU}_c$.
- **Pixel accuracy** (`pixel_acc`): $\sum_c n_{cc} / N$. Reference only.
- **Balanced accuracy** (`balanced_acc`): $\frac{1}{4}\sum_c \mathrm{recall}_c$. Reference only.
- **Cohen's kappa** (`kappa`): $\kappa = (p_o - p_e) / (1 - p_e)$, with $p_o = \sum_c n_{cc} / N$ and $p_e = \sum_c (\sum_j n_{cj})(\sum_i n_{ic}) / N^2$. 0 means chance agreement. Reference only.
- **Tumour Dice** (`tumour_Dice`): Dice of tumour T = {Invasive, In situ} after merging the classes into T and R = {Other, Normal gland}: $2n_{TT} / (2n_{TT} + n_{TR} + n_{RT})$, where $n_{TR} = \sum_{i \in T, j \in R} n_{ij}$ and so on.
- **3-class mIoU** (`mIoU_3class`): mIoU of the 3 × 3 matrix with classes {Other}, {Invasive, In situ}, {Normal gland}.
- **In situ→Invasive rate** (`insitu_as_invasive`): $n_{21} / \sum_j n_{2j}$, the share of true In situ pixels predicted as Invasive. **Lower is better.**
- **Subtype balanced accuracy** (`subtype_bacc`): $\frac{1}{2}\left(\frac{n_{11}}{n_{11} + n_{12}} + \frac{n_{22}}{n_{21} + n_{22}}\right)$, on tumour pixels predicted as one of the two tumour classes. Stored, not part of the panel.

### 8.2 Per-unit metrics (each ROI or patient counts once)

A unit $u$ is an ROI (Validation has 46) or a patient (29). Its confusion matrix $n^{(u)}_{ij}$ sums its patches. Class $c$ counts in unit $u$ when $TP_c + FP_c + FN_c > 0$ there, that is, when it appears in the truth or in the prediction. So a false alarm in a unit without that class scores 0. $\mathrm{mIoU}^{(u)}$ is the mean of the IoUs that count.

- **Per-ROI mIoU** (`per_roi.mIoU`; `roi_mIoU` in `ci95` and `deltas`): the mean of $\mathrm{mIoU}^{(u)}$ over ROIs.
- **Worst-10% ROI mIoU** (`per_roi.mIoU_worst10`; `roi_mIoU_worst10`): the mean of the $\lceil 0.1R \rceil$ lowest $\mathrm{mIoU}^{(u)}$, which is 5 of 46 ROIs on Validation.
- **Per-patient mIoU** (`per_patient.mIoU`; `patient_mIoU`): the same mean over patients.
- **Per-ROI IoU of a class** (`per_roi.IoU_c`, with `n_c` = the number of ROIs where the class counts): the mean of $\mathrm{IoU}^{(u)}_c$ over those ROIs.

### 8.3 Region metrics (on ROIs stitched back from the patches)

Patches are put back in their ROI. Pixels labelled 255 and areas without a patch are not scored. Counts are summed over all ROIs before dividing.

- **Boundary F1 per class** (`BF_c`) and **its mean** (`regions.mBF`; `mBF`):
  - Edge pixels $E^p_c$ (prediction) and $E^g_c$ (truth) are the pixels of class $c$ that have an 8-neighbour of another class inside the valid area.
  - $d$ is the Euclidean distance in pixels, and the tolerance is $\tau = 16$ px ≈ 7.8 µm.
  - $P_c = |\{e \in E^p_c : d(e, E^g_c) \le \tau\}| / |E^p_c|$ and $R_c = |\{e \in E^g_c : d(e, E^p_c) \le \tau\}| / |E^g_c|$.
  - $\mathrm{BF}_c = 2P_cR_c / (P_c + R_c)$, and `mBF` is the mean over the 4 classes.
- **Normalised surface distance** (`NSD_c`, `mNSD`): the share of all edge pixels, from both maps, that lie within $\tau$ of the other map. Stored, not part of the panel.
- **Lesions**, for $c$ ∈ {2 In situ, 3 Normal gland}:
  - A lesion is an 8-connected region of class $c$ with an area of at least 1,000 px (≈ 240 µm²).
  - A true lesion is *detected* when ≥ 50% of its pixels are predicted as $c$. A predicted lesion is *correct* when ≥ 50% of its pixels are truly $c$.
  - **Lesion recall** (`lesion_recall_c`) = detected ÷ true lesions.
  - **Lesion precision** (`lesion_precision_c`) = correct ÷ predicted lesions.
  - **Lesion F1** (`lesion_F1_c`) = $2PR / (P + R)$ of the two.
  - **Counts**, in regions: `lesions_c` (true lesions), `found_c` (detected) and `pred_lesions_c` (predicted lesions). Report them as "found k of n".

### 8.4 Robustness and uncertainty

- **Per-source mIoU** (`per_source.<TCGA|RUMC|JB>.mIoU`): mIoU on the patches of one source only.
- **Patient bootstrap 95% CI** (`ci95.<key>`):
  - Draw the 29 patients with replacement, 1,000 times, and recompute the metric on the drawn patients; a patient drawn twice counts twice.
  - The interval runs from the 2.5th to the 97.5th percentile, in the units of the metric.
  - It covers the pooled metrics, the per-unit means and, when the predicted pixels exist, the region metrics (`Resampler` in the code).
- **Paired bootstrap of a difference** (`deltas.<source>.<key>`):
  - $\Delta = m(A) - \frac{1}{K}\sum_k m(B_k)$, where $B_1, \dots, B_K$ are the baseline's runs, for example the control's three seeds.
  - It is computed on the same drawn patients for A and B, 2,000 times.
  - The output gives Δ on all patients, the 95% percentile interval, and `frac_not_gain` = P(Δ ≤ 0), the share of resamples with Δ ≤ 0.
  - It covers every key in Sections 8.1–8.3. For the In situ→Invasive rate a negative Δ is the gain.
- **Seed SD and threshold**: the sample SD over seeds (divisor n − 1). The threshold for a difference of two 3-seed means is SD·√(2/3) (Section 5.3).
- **Kendall τ** (`rank_agreement_with_mIoU`): $(C - D) / (C + D)$ over pairs of models, with C concordant and D discordant pairs. Pairs with a tie or a missing value are skipped.

Not used (reasons in Section 4): fwIoU = $\sum_c w_c\,\mathrm{IoU}_c$ with $w_c$ the class's pixel share; Hausdorff distance and HD95; ECE and Brier score.

## References

- Maier-Hein, Reinke, et al. Metrics reloaded: recommendations for image analysis validation. *Nature Methods* 21, 195–212 (2024). https://doi.org/10.1038/s41592-023-02151-z
- Reinke, Tizabi, Baumgartner, et al. Understanding metric-related pitfalls in image analysis validation. *Nature Methods* 21, 182–194 (2024). https://doi.org/10.1038/s41592-023-02150-0
- Wang, Berman, Rannen-Triki, et al. Revisiting evaluation metrics for semantic segmentation: optimization and evaluation of fine-grained intersection over union. *NeurIPS* Datasets and Benchmarks (2023). https://arxiv.org/abs/2310.19252
- Cheng, Girshick, Dollár, Berg, Kirillov. Boundary IoU: improving object-centric image segmentation evaluation. *CVPR* (2021). https://arxiv.org/abs/2103.16562
- Csurka, Larlus, Perronnin. What is a good evaluation measure for semantic segmentation? *BMVC* (2013). https://doi.org/10.5244/C.27.32
- Nikolov, Blackwell, et al. Clinically applicable segmentation of head and neck anatomy for radiotherapy (normalised surface Dice). *J Med Internet Res* 23(7), e26151 (2021).
- Maier-Hein, Eisenmann, et al. Why rankings of biomedical image analysis competitions should be interpreted with care. *Nature Communications* 9, 5217 (2018).
- Guo, Pleiss, Sun, Weinberger. On calibration of modern neural networks. *ICML* (2017).
- TIGER challenge: tissue segmentation scored with per-class Dice for tumour and stroma. https://tiger.grand-challenge.org/
