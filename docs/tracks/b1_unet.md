# B1 experiments (U-Net R34)

> Moved from the README of branch `b1-experiments` (git authors: wangyucheng, negyvosiosko) when it was merged into `main` on 2026-12-18. The text is unchanged; only the title, heading levels and relative link paths were adjusted, and the line the authors marked "(to be deleted)" was left out.

## U-Net Direction A: data-side changes (Validation)

Plan: [docs/unet_experiment_plan.md](../unet_experiment_plan.md). Direction A changes only what the model sees during training (`data.*`). It keeps the B1 model (U-Net R34) and the B1 loss (plain cross-entropy).

**Why this direction.** B1 scores IoU 0.003 on In situ and 0.000 on Normal gland (see [Initial results](../background.md#initial-results-validation)). Two of the [key challenges](../background.md#key-challenges) explain most of this:

- **C1, class imbalance.** In situ and Normal gland are 3.3% and 0.8% of pixels and appear in only 271 and 127 training patches. With uniform sampling and plain cross-entropy, the model can predict only Other and Invasive tumor and still get a low training loss. Class-aware sampling (M1) shows patches that contain the rare classes more often.
- **C3, stain and source shift.** TCGA slides are stained about twice as dark as RUMC, and Normal gland comes mostly from the paler RUMC and JB slides. The model may learn "pale = Normal gland" instead of gland shape. HED stain augmentation (M3), with color and geometric augmentation as follow-ups, breaks this shortcut.

**Setup.** Same as B1 (U-Net R34, CE loss, AdamW lr 3e-4, warmup + cosine, batch 8, seed 42), except for 30 epochs instead of 10. Each run builds on the previous one, changing one setting:

| Run | Change | Config |
|-----|--------|--------|
| ud1 | Class-aware sampler; In situ ×3, Normal gland ×6 | `data.sampler=class_aware` |
| ud2 | Sampler weights ×6 / ×12 | `data.sampler_weights.insitu=6`, `normal=12` |
| ud3 | ud2 + HED stain augmentation | `data.aug.hed=true` |
| ud4 | ud3 + brightness/contrast/saturation jitter | `data.aug.color=true` |
| ud5 | ud4 + random scale and arbitrary-angle rotation | `data.aug.geo=true` |

ud3 uses ×6 / ×12 because ud2 scored higher than ud1. The plan defined ud5 as ud3 + geo, but the run that was done also has color jitter on, so it is ud4 + geo.

**Results.** "Stable" is the mean over the last 6 epochs. The plan selects settings by stable mIoU, because single-epoch scores move by 0.02–0.03 (C4). Per-class columns are stable IoU.

| Run | Best mIoU (epoch) | Stable mIoU | Other | Invasive | In situ | Normal gland |
|-----|------------------:|------------:|------:|---------:|--------:|-------------:|
| B1 (10 ep, reference) | 0.352 (10) | – | 0.783 | 0.623 | 0.003 | 0.000 |
| ud1 | 0.450 (10) | 0.427 | 0.778 | 0.554 | 0.061 | **0.315** |
| ud2 | 0.464 (10) | 0.439 | **0.787** | 0.568 | 0.091 | 0.312 |
| ud3 | 0.464 (16) | **0.447** | 0.783 | 0.585 | 0.108 | 0.312 |
| ud4 | **0.475** (16) | **0.447** | 0.786 | **0.611** | **0.116** | 0.273 |
| ud5 | 0.447 (20) | 0.424 | 0.777 | 0.540 | 0.094 | 0.286 |

- **The sampler fixes most of C1.** With class-aware sampling the U-Net starts predicting Normal gland (0 → about 0.31), and In situ rises from 0.003 to 0.06–0.09. This is the largest gain in Direction A.
- **The later steps are within noise.** ud1 → ud2 → ud3 → ud4 each change stable mIoU by less than 0.03, the threshold the plan set for a single seed. HED (ud3) and color jitter (ud4) raise In situ a little (0.09 → 0.11 → 0.12). ud3 and ud4 tie for the best stable mIoU (0.447).
- **Geometric augmentation hurts.** ud5 is 0.023 below ud4 and scores lower in almost every epoch from 15 to 30, mostly from a drop in Invasive tumor.
- **Common classes pay a cost.** Invasive tumor in ud1–ud5 (0.54–0.61) is mostly more than 0.02 below B1 (0.623). Oversampling the rare classes shifts some Invasive pixels to In situ. The B1 number is from a 10-epoch run, so this needs to be confirmed against a 30-epoch baseline.
- **In situ is still the weakest class (C2).** Even the best run reaches only about 0.12. Changing the data does not give the model the wider context it needs to tell In situ from Invasive tumor.

Limits: one seed per run; trained on Apple MPS (about 8 h per run); the 30-epoch baseline `u0_baseline` has not been run yet, so the B1 row is only a reference. Rerunning ud3 with the same seed gave identical metrics and weights, so the training is deterministic on this setup.
*------*
## U-Net Direction B: loss-side changes (Validation)

Plan: [docs/unet_experiment_plan.md](../unet_experiment_plan.md). Direction B changes only the loss (`loss.*`). It keeps the B1 model (U-Net R34) and the B1 data pipeline (uniform sampling, flips and 90° rotations only).

**Why this direction.** Direction A attacks C1 by changing how often the model *sees* rare classes. Direction B attacks C1 by changing how much the model *pays* for getting them wrong. With plain cross-entropy, a pixel of Normal gland (0.8%) costs the same as a pixel of Other (62.9%), so the model can ignore the rare classes. Region losses (Dice, Lovász) score each class as a whole, and class weights raise the cost of rare-class errors.

**Setup.** Same as B1 (U-Net R34, AdamW lr 3e-4, warmup + cosine, batch 8, seed 42), except for 30 epochs instead of 10. Trained on Kaggle (T4, about 2 h per run). Every run starts from the 30-epoch baseline and changes only the loss:

| Run | Change | Config |
|-----|--------|--------|
| u0 (b1_30ep) | 30-epoch baseline, plain CE | – |
| ul1 | CE + Dice | `loss.dice=1.0` |
| ul2 | CE + Lovász-Softmax | `loss.lovasz=1.0` |
| ul3 | Class-weighted CE, weights ∝ freq^-0.5 | `loss.class_weights=sqrt_inv` |
| ul4 | Focal loss only | `loss.ce=0`, `loss.focal=1.0` |
| ul5 | Class-weighted CE, weights ∝ freq^-0.25 | `loss.class_weights=[0.552, 0.648, 1.155, 1.644]` |
| ul6 | Class-weighted CE, weights ∝ freq^-1.0 | `loss.class_weights=[0.040, 0.076, 0.762, 3.123]` |
| ul1_cw (extra) | ul1 + hand-set weights | `loss.dice=1.0`, `loss.class_weights=[1, 1, 3, 2]` |

The plan defines ul5/ul6 as the best of ul1–ul4 with its weight ×0.5 and ×2.0. ul3 won, but multiplying all four class weights by one number only rescales the loss, so we changed the exponent instead (0.25 and 1.0 around ul3's 0.5). Weights are normalized to mean 1 from the training pixel shares (62.8 / 33.1 / 3.3 / 0.8%).

**Results.** "Stable" is the mean over the last 6 epochs; per-class columns are stable IoU. Δ is stable mIoU minus u0.

| Run | Best mIoU (epoch) | Stable mIoU | Δ | Other | Invasive | In situ | Normal gland |
|-----|------------------:|------------:|------:|------:|---------:|--------:|-------------:|
| u0 (b1_30ep) | 0.429 (20) | 0.417 | – | 0.781 | 0.560 | 0.065 | 0.263 |
| ul1 | 0.438 (14) | 0.429 | +0.012 | 0.776 | 0.560 | 0.059 | 0.324 |
| ul2 | 0.431 (27) | 0.426 | +0.009 | **0.781** | 0.542 | 0.062 | 0.317 |
| ul3 | **0.448** (26) | **0.441** | **+0.024** | 0.765 | 0.550 | 0.075 | **0.373** |
| ul4 | 0.442 (20) | 0.421 | +0.004 | 0.774 | **0.577** | **0.098** | 0.237 |
| ul5 | 0.443 (19) | 0.425 | +0.008 | 0.779 | 0.568 | 0.091 | 0.261 |
| ul6 | 0.368 (26) | 0.349 | −0.068 | 0.715 | 0.485 | 0.068 | 0.129 |
| ul1_cw | 0.433 (27) | 0.426 | +0.009 | 0.771 | 0.547 | 0.055 | 0.332 |

- **Class weights (ul3) give the largest gain.** Stable mIoU rises by 0.024, almost all from Normal gland (0.263 → 0.373), the highest Normal gland score in Directions A and B. This clears the 0.0164 single-seed threshold in the main plan but not the 0.03 used for Direction A, so it needs more seeds.
- **Dice and Lovász help Normal gland only.** Both lift it to about 0.32, but stable mIoU moves by about 0.01, within noise. Neither helps In situ.
- **Weighting strength has a sweet spot.** freq^-0.25 (ul5) is too weak to move Normal gland, freq^-0.5 (ul3) is best, and freq^-1.0 (ul6) collapses: Other gets weight 0.04, every class drops, and the score swings between epochs.
- **Focal loss trades Normal gland for In situ.** ul4 has the best In situ in Direction B (0.098) and the best Invasive tumor, but Normal gland falls below u0, so the net change is about zero.
- **In situ stays below 0.10 for every loss (C2).** Changing what the model pays for errors does not give it the context it needs.
- **Compared with Direction A**, the sampler (ud1–ud4) helps In situ more and class weights (ul3) help Normal gland more. They act on different classes, so ul3 is the Direction B candidate for the combined run.

Limits: one seed per run. u0 is the 30-epoch baseline for both directions; Direction A's numbers came from MPS and Direction B's from Kaggle, so small differences between the two directions may come from the hardware.
*------*

*------*
## Combined runs (Direction A + B)

Both runs start from ud4 (class-aware sampler 6/12 + HED + color jitter) on B1 U-Net R34, 30 epochs. Δ is stable mIoU minus u0.

| Run | Change on top of ud4 | Seed | Best mIoU (epoch) | Stable mIoU | Δ | Other | Invasive | In situ | Normal gland |
|---|---|---|---|---|---|---|---|---|---|
| uc1 | + sqrt_inv class weights (ul3) | 42 | 0.450 (17) | 0.426 | +0.009 | 0.767 | 0.568 | 0.092 | 0.278 |
| uc2 | + Dice 1.0 (ul1) | 42 | 0.472 (16) | 0.453 | +0.036 | 0.781 | 0.597 | 0.119 | 0.316 |
| uc2 | + Dice 1.0 (ul1) | 43 | 0.468 (16) | 0.432 | +0.015 | 0.784 | 0.593 | 0.080 | 0.273 |
| uc2 | + Dice 1.0 (ul1) | 44 | 0.478 (7) | 0.437 | +0.020 | 0.779 | 0.596 | 0.111 | 0.261 |
| **uc2 mean ± std** | | 42–44 | 0.473 | **0.441 ± 0.011** | **+0.024** | 0.781 ± 0.003 | 0.595 ± 0.002 | 0.103 ± 0.021 | 0.283 ± 0.029 |

- **Stacking two rare-class boosts over-compensates (uc1).** The sampler and class weights both push In situ and Normal gland, and together they score below ud4 alone (0.426 vs 0.447).
- **Dice is the gentler partner (uc2).** Stable mIoU 0.441 ± 0.011 over 3 seeds, +0.024 over u0.
- **Seed variance is about 0.02.** Seed 42 alone (0.453) looked better than ud4 (0.447), but the 3-seed mean (0.441) does not. Other and Invasive barely move between seeds; In situ and Normal gland swing the most because they have few pixels.

## B1 conclusion

The best B1 configuration is uc2: class-aware sampler 6/12 + HED + color jitter + CE + Dice 1.0. Over 3 seeds its stable Val mIoU is 0.441 ± 0.011, +0.024 over u0 (0.417). The gain comes from the rare classes: In situ 0.065 → 0.103 and Normal gland 0.263 → 0.283, while Other and Invasive tumor stay about the same. Stacking two rare-class boosts (uc1) over-compensates. In situ remains the hardest class, and seed-to-seed variance (~0.02) is about as large as most single changes.
*------*
