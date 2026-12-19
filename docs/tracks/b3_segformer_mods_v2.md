# B3 modifications, three seeds (SegFormer MiT-B2)

> Moved from the README of branch `exp/b3-mods-v2` (git author: lihaodeng) when it was merged into `main` on 2026-12-18. The text is unchanged; only the title, heading levels and relative link paths were adjusted.
>
> 2026-12-19 (Issue #5): M1 and M2 alone gained seed 44, so every config now has seeds 42–44. The tables and the notes on M1 and M2 were updated. The full metric panel is in [b3_tables/evaluation_validation.json](b3_tables/evaluation_validation.json).

## B3 modifications (Validation)

We applied M1–M3 to B3 (SegFormer MiT-B2) one change at a time, then tried two combinations. Configs: [configs/b3_mods/](../../configs/b3_mods/). Comparisons follow the [Evaluation protocol](../../README.md#evaluation-protocol).

Setup: same recipe as the baselines (10 epochs, batch size 8, AdamW lr 3e-4), trained in fp32 on a CUDA GPU (RTX 3060 12 GB), about 36–41 minutes per run. The reference is B3 rerun under these settings, `b3_sd42`–`44`, so every comparison below uses the same code, hardware and precision. Its best mIoU over three seeds is 0.462 ± 0.006, close to the protocol's control (0.464, same recipe on another machine) and below the 0.483 of the single Apple MPS run.

**Two options, listed side by side:**

- **M1 + M3 with the B2 recipe settings** (`m1m3_b2recipe`): the highest mIoU, but it raises Normal gland false alarms, which lowers per-ROI and per-patient mIoU.
- **M3, HED stain jitter** (`m3_hed`): a smaller gain, and no must-check metric moves against it.

### Decision on stable mIoU

Weights: stable mIoU, the mean Validation mIoU over the last 20% of evaluations (the last 2 of 10 epochs). Values are mean ± SD over seeds 42–44, and per-class IoU is also the stable value. Δ is against the 3-seed mean of B3. A difference counts when Δ ≥ 0.0134 between 3-seed means, or Δ ≥ 0.0164 for a one-seed screen ([docs/evaluation.md](../evaluation.md#53-when-a-difference-counts), Section 5.3).

| Config | Change | Seeds | Stable mIoU | Δ | Counts? | Best mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|---|---|--:|--:|--:|---|--:|--:|--:|--:|--:|
| `b3_sd4*` | none | 3 | 0.450 ± 0.009 | | | 0.462 ± 0.006 | 0.800 | 0.645 | 0.116 | 0.239 |
| `m1_sampling_sd4*` | M1 class-aware sampling (In situ +4, Normal gland +4) | 3 | 0.466 ± 0.008 | +0.016 | Yes (seed 44 alone: +0.007) | 0.479 ± 0.021 | 0.801 | 0.631 | 0.118 | 0.314 |
| `m2_ce_dice_sd4*` | M2 CE + Dice (1:1) | 3 | 0.470 ± 0.006 | +0.020 | Yes | 0.481 ± 0.018 | 0.798 | 0.649 | 0.123 | 0.310 |
| `m3_hed_sd4*` | M3 HED stain jitter (scale ±0.25, shift ±0.05) | 3 | 0.472 ± 0.009 | +0.022 | Yes | 0.483 ± 0.002 | 0.798 | 0.645 | 0.125 | 0.319 |
| `m2m3_ce_dice_hed_sd4*` | M2 + M3 | 3 | 0.479 ± 0.016 | +0.029 | Yes; not against M3 (+0.007) | 0.484 ± 0.018 | 0.800 | 0.638 | 0.144 | 0.335 |
| `m1m3_sampling_hed_sd4*` | M1 + M3, our settings | 3 | 0.461 ± 0.014 | +0.011 | No | 0.473 ± 0.015 | 0.796 | 0.646 | 0.123 | 0.279 |
| `m1m3_b2recipe_sd4*` | M1 + M3, settings of `b2_m13_samp_hed` | 3 | 0.487 ± 0.011 | +0.037 | Yes; just against M3 (+0.015); not against M2 + M3 (+0.008) | 0.514 ± 0.021 | 0.800 | 0.653 | 0.133 | 0.362 |

Settings of the two M1 + M3 rows:

| | Class-aware sampling | Augmentation |
|---|---|---|
| Our settings | +4 for a patch with any In situ, +4 for any Normal gland | HED, scale U(0.75, 1.25), shift U(−0.05, 0.05) |
| B2 recipe | defaults: +3 for In situ share ≥ 1%, +6 for Normal gland share ≥ 1% | HED at the default strength (0.05) plus colour jitter |

Both keep fp32 like every other B3 run here (the B2 runs used fp16).

- M3, M2 + M3 and M1 + M3 with the B2 recipe beat B3 by more than 0.0134. M1 alone (+0.016) and M2 alone (+0.020) also pass with three seeds. M1's seed 44 gains only 0.007.
- M1 + M3 with the B2 recipe beats M3 by 0.015, just above 0.0134. It beats M2 + M3 by only 0.008, which is no clear difference.
- M1 + M3 with our own settings gains 0.011, below the threshold.

### Must-check metrics

Weights: best Validation epoch (`best.pt`), plain inference. Predictions were saved as PNG and scored with `scripts/evaluate.py` against the three B3 seeds ([b3_tables/evaluation_validation.json](b3_tables/evaluation_validation.json)). Δ is the 3-seed mean minus the B3 3-seed mean. The threshold is each metric's threshold for 3-seed means (Section 5.3); a move against mIoU larger than it is a flag.

| Metric | B3 | Δ M1 | Δ M2 | Δ M3 | Δ M2 + M3 | Δ M1 + M3 (ours) | Δ M1 + M3 (B2 recipe) | Threshold |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| mIoU | 0.462 | +0.017 | +0.019 | +0.021 | +0.022 | +0.012 | +0.052 | 0.013 |
| IoU Other | 0.802 | −0.002 | −0.004 | −0.003 | −0.001 | −0.006 | −0.006 | 0.004 |
| IoU Invasive | 0.634 | −0.010 | +0.015 | +0.009 | +0.005 | −0.005 | −0.012 | 0.010 |
| IoU In situ | 0.103 | +0.011 | +0.048 | +0.039 | +0.044 | +0.010 | +0.057 | 0.017 |
| IoU Normal gland | 0.308 | +0.068 | +0.017 | +0.040 | +0.040 | +0.047 | +0.171 | 0.021 |
| In situ→Invasive rate (lower is better) | 0.617 | −0.023 | −0.057 | −0.065 | −0.065 | −0.021 | −0.162 | 0.021 |
| Per-ROI mIoU | 0.567 | −0.040 | −0.026 | +0.001 | −0.023 | −0.042 | −0.063 | 0.013 |
| Per-patient mIoU | 0.546 | −0.031 | −0.007 | +0.003 | −0.011 | −0.032 | −0.049 | 0.016 |
| Boundary F1 (16 px) | 0.399 | −0.018 | +0.008 | +0.015 | +0.007 | −0.019 | −0.007 | 0.006 |
| Lesion recall In situ | 0.185 | +0.000 | +0.074 | +0.111 | +0.148 | +0.000 | +0.111 | 0.063 |
| Lesion recall Normal gland | 0.437 | +0.184 | +0.172 | +0.080 | +0.218 | +0.161 | +0.241 | 0.028 |

Regions (3-seed means; a region is at least 1,000 px):

| Config | In situ regions found (of 9) | Normal gland regions found (of 29) | Predicted In situ regions | Predicted Normal gland regions |
|---|--:|--:|--:|--:|
| B3 | 1.7 | 12.7 | 76 | 49 |
| M1 | 1.7 | 18.0 | 76 | 64 |
| M2 | 2.3 | 17.7 | 68 | 74 |
| M3 | 2.7 | 15.0 | 86 | 46 |
| M2 + M3 | 3.0 | 19.0 | 70 | 76 |
| M1 + M3 (ours) | 1.7 | 17.3 | 87 | 71 |
| M1 + M3 (B2 recipe) | 2.7 | 19.7 | 118 | 79 |

"CI" below is the paired patient-bootstrap 95% CI of one seed against the B3 seeds.

- **M3 moves no must-check metric against mIoU.** In situ IoU rises by 0.039, Normal gland IoU by 0.040, and the In situ→Invasive rate falls by 0.065. Boundary F1 rises by 0.015, and per-ROI and per-patient mIoU stay level. It predicts no more Normal gland regions than B3 (46 vs. 49) but finds more of them (15.0 vs. 12.7 of 29). The gains are uncertain. For seeds 42, 43 and 44, the change in In situ IoU is +0.052 [−0.025, +0.144], +0.045 [−0.016, +0.116] and +0.020 [−0.088, +0.117], and in Normal gland IoU +0.046 [−0.051, +0.156], +0.018 [−0.091, +0.114] and +0.056 [−0.003, +0.149]. Every one of these CIs, and that of mIoU, includes 0. The best mIoU of its three seeds lies within 0.004 (0.481–0.485).
- **M1 + M3 with the B2 recipe trades per-case scores for rare-class recall.** It finds the most Normal gland regions (19.7 of 29). Normal gland IoU rises by 0.171: +0.176 [+0.006, +0.267], +0.167 [−0.253, +0.350] and +0.169 [−0.048, +0.309] for seeds 42, 43 and 44, so the CI excludes 0 for 1 of 3 seeds. In situ IoU rises by 0.057, with every CI including 0: +0.036 [−0.032, +0.103], +0.084 [−0.025, +0.180] and +0.052 [−0.076, +0.194]. The In situ→Invasive rate falls by 0.162. But it also predicts Normal gland in ROIs and patients that have none: Normal gland appears in the truth or the prediction for 14–21 of the 29 patients, against 10–14 for B3. Each such false alarm scores 0 for that class in that ROI or patient. Per-ROI mIoU falls by 0.063 and per-patient mIoU by 0.049, with the CI excluding 0 for 2 of 3 seeds, so by the protocol this is a real trade-off. Invasive IoU (−0.012), Other IoU (−0.006) and boundary F1 (−0.007) are also flags.
- **Every change with M1 shows the same trade-off.** M1 alone (−0.040 and −0.031) and M1 + M3 with our settings also lower per-ROI and per-patient mIoU beyond their thresholds. M1's seed 44 is the exception: at its best epoch it gains neither mIoU (−0.001) nor Normal gland IoU (−0.009), and its per-ROI and per-patient mIoU stay level (−0.010 and +0.003). The B2 results (branch `b2-experiments`) show the same with M1.
- **The settings of M1 + M3 matter.** With our sampling weights and a stronger HED jitter without colour jitter, M1 + M3 gains only 0.011 stable mIoU, and its In situ gain disappears. With the B2 recipe it gains 0.037, close to its 0.042 on B2. The two rows differ in both the sampling weights and the augmentation, so we cannot say which of the two matters more.
- **M2 (CE + Dice) depends on the seed.** Its three seeds gain +0.013, +0.026 and +0.020 in stable mIoU (mean +0.020). It lowers per-ROI mIoU by 0.026, beyond its threshold, though the CI of every seed includes 0. M2 + M3 is higher than M3 by 0.007, which is no clear difference, and its three seeds spread over 0.465–0.500 at the best epoch.
- **In situ remains the main error (C2).** M3 still labels 55% of In situ pixels as Invasive tumor (B3: 62%) and finds 2.7 of the 9 In situ regions.
- **Validation has only 29 patients.** The patient-bootstrap 95% CI of each model's mIoU is about 0.12–0.17 wide. For M3 it is 0.401–0.570, 0.412–0.549 and 0.406–0.564 over the three seeds.
- **These changes help B3 more than stronger models.** In the week-2 option runs in `docs/results.md` (branch `results-w2-w3`), HED and class-aware sampling moved the 3-seed stable mIoU of Phikon-v2 and ConvNeXt by −0.007 to +0.009.
- **Test.** These B3 runs are not on the Test list (Section 5.5), so they have no Test score.

Reproduce (about 36–41 minutes per training run and 1 minute per prediction on an RTX 3060, fp32):

```bash
# train and predict one run (repeat for each config in configs/b3_mods/)
python scripts/train.py --config configs/b3_mods/m3_hed_sd42.yaml
python scripts/predict.py --weights weights/v2_b3_m3_hed_sd42/best.pt --split validation --mode plain --save-png

# must-check metrics: every config, seeds 42-44, against the three B3 seeds
SRC=""
for c in m1_sampling m2_ce_dice m3_hed m2m3_ce_dice_hed m1m3_sampling_hed m1m3_b2recipe; do
  for s in 42 43 44; do SRC="$SRC outputs/v2_b3_${c}_sd$s/pred_validation_plain"; done
done
python scripts/evaluate.py $SRC \
    --baseline outputs/v2_b3_sd42/pred_validation_plain outputs/v2_b3_sd43/pred_validation_plain \
               outputs/v2_b3_sd44/pred_validation_plain \
    --out docs/tracks/b3_tables/evaluation_validation.json
```

Code changes outside `configs/b3_mods/`: `src/transforms.py` and `src/config.py` gain one option, `aug.hed_beta_sigma`, so the HED shift can differ from the scale. Its default (`None`, shift = scale) keeps the earlier behaviour. Every existing config merges to the same settings as before, and with HED on at the default strength the augmentation output is pixel-identical.
