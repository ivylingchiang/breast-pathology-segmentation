# B3 modifications, seed-42 screen (SegFormer MiT-B2)

> Moved from `README_B3.md` on branch `exp/b3` (git author: hank0528) when it was merged into `main` on 2026-12-18. The text is unchanged; only the title and relative link paths were adjusted (the links were written for a file in `docs/`).

These experiments use [B3](../../configs/b3_segformer_mitb2.yaml), a SegFormer with an ImageNet-pretrained MiT-B2 encoder, for four-class breast pathology segmentation. Each run uses the provided Train and Validation splits, seed 42, batch size 8, and 10 epochs. Label `255` is excluded from the loss and metrics.

## What changed

| ID | Change | Implementation |
|---|---|---|
| M1 | Class-aware patch sampling | Sample training patches with replacement. A patch starts at weight 1, gains 3 if at least 1% of its valid pixels are In situ, and gains 6 if at least 1% are Normal gland. The two increments add when both conditions hold. |
| M2 | Cross-entropy plus soft Dice | Add soft Dice loss to the baseline cross-entropy with a coefficient of 1.0 to encourage region overlap. |
| M3 | HED stain augmentation | Convert training images from RGB to HED, multiply each stain channel by a random factor from 0.95 to 1.05, add a random offset from −0.05 to +0.05, and convert back to RGB. |

## Validation results

Best mIoU is the highest pooled four-class Validation mIoU during training. Stable mIoU is the mean of the last two Validation epochs. The change in stable mIoU is relative to the local B3 seed 42 run.

| Setup | Configuration | Best mIoU | Stable mIoU | Stable Δ vs. B3 |
|---|---|---:|---:|---:|
| B3 | [b3_segformer_mitb2.yaml](../../configs/b3_segformer_mitb2.yaml) | 0.4706 | 0.4604 | — |
| M1 | [b3_m1_sampling.yaml](../../configs/b3_m1_sampling.yaml) | 0.4872 | 0.4615 | +0.0011 |
| M2 | [b3_m2_dice.yaml](../../configs/b3_m2_dice.yaml) | 0.4664 | 0.4622 | +0.0018 |
| M3 | [b3_m3_hed.yaml](../../configs/b3_m3_hed.yaml) | 0.4648 | 0.4607 | +0.0003 |
| M1 + M2 | [b3_m1_m2.yaml](../../configs/b3_m1_m2.yaml) | 0.4711 | 0.4704 | +0.0100 |
| **M2 + M3** | [b3_m2_m3.yaml](../../configs/b3_m2_m3.yaml) | **0.5047** | **0.4799** | **+0.0195** |
| M1 + M2 + M3 | [b3_m1_m2_m3.yaml](../../configs/b3_m1_m2_m3.yaml) | 0.4770 | 0.4575 | −0.0029 |

M2 + M3 scored highest on both mIoU summaries. When rescored from its best checkpoint with plain inference, its pooled mIoU gain over B3 was +0.0341, with a paired patient-bootstrap 95% confidence interval of [−0.0264, +0.0827]. Its lesion-level F1 scores were lower for both In situ and Normal gland. These are single-seed Validation screening results. Three-seed confirmation is pending.

- [Training comparison (CSV)](../b3_validation_seed42.csv)
- [Full evaluation of the best checkpoints](../b3_validation_seed42_full_metrics.txt)
- [Project evaluation protocol](../evaluation.md)

## Reproduce a run

Set up the data and environment as described in the project [README](../../README.md). Run these commands from the repository root to reproduce B3 and M2 + M3.

```bash
python scripts/train.py --config configs/b3_segformer_mitb2.yaml
python scripts/train.py --config configs/b3_m2_m3.yaml
```
