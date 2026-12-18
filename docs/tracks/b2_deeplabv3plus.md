# B2 modifications (DeepLabV3+ R34)

> Moved from the README of branch `b2-experiments` (git author: ChinHan Ku) when it was merged into `main` on 2026-12-18. The text is unchanged; only the title, heading levels and relative link paths were adjusted, and the README's closing "To be added" line was left out. On 2026-12-19 the author added the link to the figures and tables page below, and corrected three numbers in the decision table that had been rounded twice: `b2_base` SD 0.012 → 0.011, `b2_m3_hed` stable mIoU 0.451 → 0.450 and its Δ +0.034 → +0.033 (exact values 0.0115, 0.4505 and 0.0335 from `scripts/compare_seeds.py`; no decision changes).

## B2 modifications (Validation)

We applied M1–M3 to B2 (DeepLabV3+ R34) one change at a time, then combined the changes that helped. Configs: [configs/b2/](../../configs/b2/). Comparisons follow the [Evaluation protocol](../../README.md#evaluation-protocol).

Setup: same as the baselines, except training ran on a CUDA GPU (Quadro RTX 4000) with fp16 mixed precision. The reference is B2 rerun under these settings, `b2_base`, with seeds 42–44, so every comparison below uses the same code, hardware and precision. Its best mIoU over three seeds is 0.433 ± 0.015, close to the 0.437 measured on Apple MPS. The protocol's control (B3 recipe, `t1_sf2_r0`) was trained on another machine, so B2 is not compared with it here.

**Recommended B2 recipe: M3 (`b2_m3_hed`), HED + colour augmentation.**

Figures (confusion matrices, scores by source, whole-ROI predictions) and the full tables, including per-seed 95% CIs: [b2_deeplabv3plus_tables.md](b2_deeplabv3plus_tables.md).

### Decision on stable mIoU

Weights: stable mIoU, the mean Validation mIoU over the last 20% of evaluations (the last 2 of 10 epochs). Values are mean ± SD over seeds 42–44, and per-class IoU is also the stable value. For 3-seed rows, Δ is against the 3-seed mean of `b2_base`. For one-seed screen rows, Δ is against `b2_base` seed 42 (0.406), the same pairing as `scripts/plan.py`. A difference counts when Δ ≥ 0.0134 between 3-seed means, or Δ ≥ 0.0164 for a one-seed screen ([docs/evaluation.md](../evaluation.md#53-when-a-difference-counts), Section 5.3).

| Config | Change | Seeds | Stable mIoU | Δ | Counts? | Best mIoU | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland |
|--------|--------|------:|------------:|--:|---------|----------:|----------:|-------------:|------------:|-----------------:|
| `b2_base` | none | 3 | 0.417 ± 0.011 | | | 0.433 ± 0.015 | 0.773 | 0.554 | 0.086 | 0.255 |
| `b2_m1_samp` | M1 class-aware sampling | 3 | 0.435 ± 0.016 | +0.018 | Yes, just | 0.456 ± 0.018 | 0.762 | 0.551 | 0.082 | 0.345 |
| `b2_m3_hed` | M3 HED + colour augmentation | 3 | 0.450 ± 0.021 | +0.033 | Yes | 0.454 ± 0.021 | 0.777 | 0.579 | 0.111 | 0.335 |
| `b2_m2_dice` | M2 CE + Dice | 3 | 0.428 ± 0.005 | +0.011 | No; passed the screen (+0.017) | 0.443 ± 0.003 | 0.771 | 0.557 | 0.096 | 0.289 |
| `b2_m13_samp_hed` | M1 + M3 | 3 | 0.459 ± 0.007 | +0.042 | Yes; not against M3 (+0.008) | 0.481 ± 0.011 | 0.767 | 0.563 | 0.099 | 0.406 |
| `b2_m13_dice` | M1 + M3 + M2 CE + Dice | 3 | 0.461 ± 0.006 | +0.044 | Yes; not against M1 + M3 (+0.002) | 0.472 ± 0.009 | 0.769 | 0.574 | 0.105 | 0.396 |
| `b2_m2_lovasz` | M2 CE + Lovász | 1 | 0.412 | +0.006 | No (screen) | 0.447 | 0.774 | 0.539 | 0.078 | 0.258 |
| `b2_m2_wce` | M2 weighted CE | 1 | 0.416 | +0.010 | No (screen) | 0.427 | 0.747 | 0.546 | 0.086 | 0.283 |

- Screen (seed 42 against `b2_base` seed 42, threshold 0.0164): M1 (+0.048), M3 (+0.025) and CE + Dice (+0.017) passed, and were rerun with seeds 43 and 44. Lovász (+0.006) and weighted CE (+0.010) did not pass.
- M3, M1 + M3 and M1 + M3 + Dice beat `b2_base` by more than 0.0134. M1 alone (+0.018) only just passes. CE + Dice (+0.011) does not pass on 3 seeds, so it is not adopted.
- M1 + M3 beats M3 by 0.008, below 0.0134. With no clear difference, the protocol keeps the simpler option, M3 (Section 5.4, step 4). Adding Dice to M1 + M3 adds 0.002.

### Must-check metrics

Weights: best Validation epoch (`best.pt`), plain inference. Predictions were saved as PNG and scored with `scripts/evaluate.py` against the three `b2_base` seeds. Δ is the 3-seed mean minus the `b2_base` 3-seed mean. The threshold is each metric's threshold for 3-seed means (Section 5.3); a move against mIoU larger than it is a flag.

| Metric | `b2_base` | Δ M1 | Δ M3 | Δ CE + Dice | Δ M1 + M3 | Δ M1 + M3 + Dice | Threshold |
|--------|----------:|-----:|-----:|------------:|----------:|-----------------:|----------:|
| mIoU | 0.433 | +0.023 | +0.021 | +0.010 | +0.049 | +0.039 | 0.013 |
| IoU Invasive | 0.608 | −0.034 | −0.016 | −0.023 | −0.057 | −0.032 | 0.010 |
| IoU In situ | 0.081 | +0.046 | +0.024 | +0.038 | +0.041 | +0.066 | 0.017 |
| IoU Normal gland | 0.274 | +0.073 | +0.068 | +0.017 | +0.209 | +0.119 | 0.021 |
| In situ→Invasive rate (lower is better) | 0.666 | −0.149 | −0.041 | −0.102 | −0.166 | −0.174 | 0.021 |
| Per-ROI mIoU | 0.513 | −0.041 | +0.034 | −0.028 | −0.051 | −0.042 | 0.013 |
| Per-patient mIoU | 0.502 | −0.035 | +0.047 | −0.001 | −0.036 | −0.032 | 0.016 |
| Boundary F1 (16 px) | 0.304 | +0.033 | +0.031 | +0.032 | +0.049 | +0.053 | 0.006 |
| Lesion recall In situ | 0.185 | +0.111 | +0.037 | +0.222 | +0.148 | +0.111 | 0.063 |
| Lesion recall Normal gland | 0.414 | +0.149 | −0.011 | +0.184 | +0.218 | +0.172 | 0.028 |

Regions (3-seed means; a region is at least 1,000 px):

| Config | In situ regions found (of 9) | Normal gland regions found (of 29) | Predicted In situ regions | Predicted Normal gland regions |
|--------|----------------------------:|-----------------------------------:|--------------------------:|-------------------------------:|
| `b2_base` | 1.7 | 12.0 | 88 | 50 |
| M1 | 2.7 | 16.3 | 114 | 64 |
| M3 | 2.0 | 11.7 | 64 | 30 |
| CE + Dice | 3.7 | 17.3 | 76 | 75 |
| M1 + M3 | 3.0 | 18.3 | 101 | 62 |
| M1 + M3 + Dice | 2.7 | 17.0 | 135 | 56 |

"CI" below is the paired patient-bootstrap 95% CI of one seed against the `b2_base` seeds.

- **M3 improves every must-check metric except Invasive IoU.** Per-patient mIoU rises by 0.047 and per-ROI mIoU by 0.034; for each, the CI excludes 0 for 2 of 3 seeds. M3 predicts fewer rare-class regions than `b2_base` (64 vs. 88 In situ, 30 vs. 50 Normal gland), so it raises fewer false alarms. Invasive IoU falls by 0.016, a flag; its CI excludes 0 for 1 of 3 seeds.
- **M3's rare-class gains are uncertain.** Normal gland IoU rises by 0.068: per seed +0.029 (CI −0.052 to +0.146), +0.104 (+0.008 to +0.149) and +0.070 (−0.053 to +0.153). In situ IoU rises by 0.024, and its CI includes 0 for every seed. Lesion recall does not move beyond its threshold.
- **M1 trades per-case scores for rare-class recall.** With M1 + M3, more Normal gland regions are found (18.3 vs. 12.0 of 29; CI excludes 0 for 2 of 3 seeds), Normal gland IoU rises by 0.209 (2 of 3), and fewer In situ pixels are called Invasive (−0.166; 3 of 3). But the model also predicts the rare classes in ROIs that do not contain them, and each such false alarm scores 0 for that class in that ROI. Per-ROI mIoU falls by 0.051, with the CI excluding 0 for all 3 seeds, so by the protocol this is a real trade-off. Invasive IoU also falls by 0.057 (2 of 3).
- **CE + Dice helps In situ but not mIoU.** It finds 3.7 of the 9 In situ regions (`b2_base`: 1.7), the most of any B2 run, but the CI of lesion recall includes 0 for every seed. It labels fewer In situ pixels as Invasive (−0.102; CI excludes 0 for 2 of 3 seeds). In situ IoU rises by 0.038: per seed +0.088 (CI +0.017 to +0.174), +0.017 (−0.051 to +0.114) and +0.008 (−0.043 to +0.084). Its mIoU gain stays below the threshold (+0.010 at the best epoch, +0.011 stable), and per-ROI mIoU falls by 0.028 (seed 44: −0.088, CI −0.130 to −0.049). Only mIoU decides, so CE + Dice is not adopted.
- **At the best epoch, M1 + M3 leads M3 by 0.028 mIoU.** The decision uses stable mIoU (one rule per table, Section 5.3), where the lead is 0.008.
- **In situ remains the main error (C2).** M3 still labels 62% of In situ pixels as Invasive tumor (`b2_base`: 67%) and finds 2.0 of the 9 In situ regions.
- **TTA** (8 flips and rotations) changes mIoU by −0.008 to +0.008 per seed for `b2_base` and M1 + M3, so we do not use it.
- **Validation has only 29 patients.** The patient-bootstrap 95% CI of each model's mIoU is about 0.15 wide; for M3 it is 0.347–0.525, 0.401–0.541 and 0.370–0.522 over the three seeds.
- **Test.** B2 is not on the Test list (Section 5.5), so it has no Test score.

Reproduce (about 10 minutes per training run and 2 minutes per prediction on a Quadro RTX 4000):

```bash
./scripts/run_b2.sh                     # every config in configs/b2/ with seed 42
SEEDS="43 44" ./scripts/run_b2.sh configs/b2/b2_{base,m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}.yaml
python scripts/compare_seeds.py b2_ --ref b2_base      # decision table (stable mIoU)
for r in b2_{base,m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}_sd{42,43,44}; do
  python scripts/predict.py --run $r --split validation --mode plain --save-png
done
python scripts/evaluate.py outputs/b2_{m1_samp,m3_hed,m2_dice,m13_samp_hed,m13_dice}_sd{42,43,44}/pred_validation_plain \
    --baseline outputs/b2_base_sd{42,43,44}/pred_validation_plain --out outputs/b2_evaluation_validation.json
```
