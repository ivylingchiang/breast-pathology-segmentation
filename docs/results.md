# Results (weeks 1–7, Validation and Test)

This page collects the experiment results of weeks 1–7 (up to 2026-12-21), the choice of the final model, the Test results, and a comparison with the other branches of the repository (Section 10). Every number is on the Validation split (29 patients) unless it is marked Test. Models, weights and settings are chosen on Validation only; Test only measures the chosen final model and the control. Test was run on 2026-12-16 for `ens_w4` and the control (Section 1.1), on 2026-12-18 for `ens_w6`, the final model chosen on Validation after week 6 (Section 14), on 2026-12-19 for `ens_w6` with the In situ filter (Section 14.5), and on 2026-12-20 for `ens_w7`, the final model chosen on Validation after week 7 (Section 15.4).

**Name of the final model.** The final model `ens_w7` (Section 15.4) is called **DualPFM-ISE** in the README and the report: a Dual Pathology Foundation Model ensemble (UNI2-h + H-optimus-0) with an In Situ Expert (three UNI2-h models trained on 1024 px crops with an In situ vs Invasive loss). The team confirmed it as the final model on 2026-12-20. This page keeps the internal names (`ens_w4`, `ens_w6`, `ens_w7`).

How the numbers were made:

- **Stable mIoU**: the mean Validation mIoU over the last 20% of a run's evaluations, logged during training (EMA weights when EMA is on). Weeks 1 and 2 decide on it.
- **Pooled mIoU of a saved prediction**: `scripts/evaluate.py` on the Validation predictions of one inference mode (`plain`, `tta`, `slide`, `tta_slide`). Weeks 3–5 and the final comparisons use it.
- **Decision rules**: [evaluation.md](evaluation.md), Section 5.4. A recipe option must beat its reference by the seed-noise threshold: 0.0164 for one seed each, 0.0134 for 3-seed means. The final model must beat the control by a paired patient bootstrap whose 95% CI excludes 0.
- **Control**: the B3 recipe (SegFormer MiT-B2) retrained with seeds 42–44 (`t1_sf2_r0_sd42`–`44`, best.pt, no TTA). Its pooled mIoU is 0.471, 0.466 and 0.456 (mean 0.464).

The raw files behind every table are in [`results/`](../results/) (Section 11).

## 1. Final model until 2026-12-18: `ens_w4`

**Since 2026-12-18 the final model is `ens_w6`** (Section 14): `ens_w4`, with the split between In situ and Invasive taken from three week-6 UNI2-h runs. Validation 0.655, Test 0.589. `ens_w4` was moved to `outputs/final_ens_w4`. This section describes `ens_w4` as it was. Since 2026-12-19 it also drops small or uncertain In situ areas of each stitched ROI (Section 14.6, A6): Validation 0.665, per-ROI mIoU 0.710; Test 0.595, run once on 2026-12-19 (Section 14.5).

`outputs/final` held `ens_w4`, published by the week-4 runner on 2026-12-12 17:41 after `scripts/decide_final.py` passed both of its checks (Section 6.3). The previous final, `ens_w2b` (Section 5), is kept in `outputs/final_before_w4`. Week 5 (Section 7) did not change it: its ensemble, `ens_w5`, ties with `ens_w4` on Validation (+0.004, CI includes 0).

| Member | Model | Recipe | Inference |
|---|---|---|---|
| `w_uni2h_e6_lr5e-05_base_sd43` | UNI2-h ViT-H/14 + UPerNet | 6 epochs, encoder LR 5e-5, base recipe, final.pt | `tta` |
| `w_hopt0_e6_lr5e-05_base_sd43` | H-optimus-0 ViT-g/14 + UPerNet | the same | `tta` |

The two members' probabilities are averaged, with no class bias. The fitted bias, [0, −0.75, 0, 0], lost 0.011 mIoU on held-out patient halves, so it was dropped.

| Metric | `ens_w4` (final) | `ens_w2b` (previous final, with bias) | Control (3-seed mean) |
|---|--:|--:|--:|
| mIoU (95% patient-bootstrap CI) | **0.625** (0.528–0.698) | 0.582 (0.487–0.647) | 0.464 |
| IoU Other / Invasive / In situ / Normal gland | 0.816 / 0.693 / 0.227 / 0.764 | 0.819 / 0.681 / 0.193 / 0.635 | 0.793 / 0.644 / 0.102 / 0.318 |
| Per-ROI / per-patient mIoU | 0.689 / 0.682 | 0.634 / 0.624 | 0.552 / 0.535 |
| Worst-10% ROI mIoU | 0.334 | 0.297 | 0.232 |
| Boundary F1 (16 px) | 0.546 | 0.471 | 0.382 |
| Tumour Dice | 0.839 | 0.830 | 0.816 |
| In situ→Invasive rate (lower is better) | 0.533 | 0.501 | 0.642 |
| In situ regions found | 3 of 9 | 2 of 9 | 1.3 of 9 |
| Normal gland regions found | 20 of 29 | 21 of 29 | 15.0 of 29 |
| mIoU by source: TCGA / RUMC / JB | 0.515 / 0.731 / 0.736 | 0.494 / 0.619 / 0.597 | 0.437 / 0.537 / 0.426 |
| Pixel accuracy / kappa | 0.858 / 0.716 | 0.855 / 0.704 | 0.830 / 0.657 |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.161 (+0.069 to +0.228)**, P(Δ ≤ 0) < 0.001 | +0.118 (+0.006 to +0.199), P(Δ ≤ 0) = 0.017 | |

Against the control, these differences also have a CI that excludes 0: per-patient mIoU +0.147 (+0.089 to +0.204), per-ROI mIoU +0.137 (+0.088 to +0.180), worst-10% ROI mIoU +0.102 (+0.049 to +0.136), Normal gland IoU +0.446 (+0.195 to +0.687) and Tumour Dice +0.023 (+0.011 to +0.037). In situ IoU gains +0.125, but its CI (−0.041 to +0.316) includes 0.

The members were chosen on Validation, so this Validation score is optimistic. The claim against the control is confirmed only if the Test CI also excludes 0. Section 1.1 has the Test result.

### 1.1 Test (run once, 2026-12-16)

Test was run once, for the two entries fixed on 2026-12-08: `ens_w4` and the control (`t1_sf2_r0_sd42`–`44`, best.pt, `plain`). Each was predicted once with `--final`. They were scored together with `scripts/evaluate.py outputs/final --split test --final --baseline <the 3 control predictions>` on 766 patches (43 ROIs, 29 patients). Nothing was changed after the Test numbers were seen, and no other model was run on Test. The commands and the log are in `results/test/` (Section 11).

| Metric | `ens_w4` Validation | **`ens_w4` Test** | Control Test (3-seed mean) | Δ Test vs control (paired patient bootstrap) |
|---|--:|--:|--:|--:|
| mIoU (95% CI) | 0.625 (0.528–0.698) | **0.565** (0.453–0.675) | 0.486 | **+0.079 (−0.012 to +0.166)**, P(Δ ≤ 0) = 0.048 |
| IoU Other / Invasive / In situ / Normal gland | 0.816 / 0.693 / 0.227 / 0.764 | 0.831 / 0.697 / 0.271 / 0.462 | 0.855 / 0.708 / 0.146 / 0.233 | −0.025 / −0.011 / +0.124 / +0.228 (every CI includes 0) |
| Per-ROI / per-patient mIoU | 0.689 / 0.682 | 0.699 / 0.655 | 0.632 / 0.599 | +0.066 (+0.023 to +0.108) / +0.056 (+0.007 to +0.099) |
| Worst-10% ROI mIoU | 0.334 | 0.281 | 0.292 | −0.012 (−0.124 to +0.078) |
| Boundary F1 (16 px) | 0.546 | 0.516 | 0.366 | +0.150 (+0.037 to +0.221) |
| Tumour Dice | 0.839 | 0.845 | 0.867 | −0.022 (−0.104 to +0.026) |
| In situ→Invasive rate (lower is better) | 0.533 | 0.476 | 0.582 | −0.107 (−0.241 to +0.034) |
| In situ regions found | 3 of 9 | 12 of 28 | 4.7 of 28 | lesion F1 +0.319 (−0.024 to +0.474) |
| Normal gland regions found | 20 of 29 | 34 of 40 | 27.3 of 40 | lesion F1 +0.337 (+0.137 to +0.519) |
| mIoU by source: TCGA / RUMC / JB | 0.515 / 0.731 / 0.736 | 0.482 / 0.565 / 0.532 | 0.449 / 0.482 / 0.473 | |
| Pixel accuracy / kappa | 0.858 / 0.716 | 0.865 / 0.723 | 0.867 / 0.733 | |

**What Test confirms.** `ens_w4` stays ahead of the control on Test, but the CI of the primary metric now includes 0: pooled mIoU +0.079 (−0.012 to +0.166). By Section 5.4, Test therefore does not confirm "better" on pooled mIoU. Per-ROI and per-patient mIoU, boundary F1 and Normal gland lesion F1 do have CIs that exclude 0. Tumour Dice, pixel accuracy and the Other and Invasive IoUs are slightly below the control, none significantly.

**Why Test is lower than Validation.** `ens_w4` drops from 0.625 to 0.565, while the control rises from 0.464 to 0.486. One part is selection: the members were chosen on Validation (Section 12). Most of the drop comes from two rare classes, each decided by few patients (In situ is present in 11 of the 29 Test patients, Normal gland in 9).

- **Normal gland, 0.764 → 0.462.** On TCGA, 533k pixels are predicted Normal gland, but only 47k of them are correct, against 112k true Normal gland pixels (IoU 0.079). On JB and RUMC it holds at 0.669 and 0.646.
- **In situ, 0.227 → 0.271 pooled, but the sources swap.** TCGA rises from 0.010 to 0.336, while RUMC falls from 0.598 to 0.000 and JB from 0.468 to 0.000. RUMC has 834k In situ pixels in Test (17.5% of the split's In situ) and none is predicted correctly. Test In situ is 81.5% TCGA, so the pooled IoU follows TCGA.

Confusion matrix on Test (rows: true class; columns: predicted class; % of each row):

| True class | Other | Invasive | In situ | Normal gland |
|---|--:|--:|--:|--:|
| Other | **90.8** | 8.4 | 0.2 | 0.6 |
| Invasive | 15.0 | **84.3** | 0.7 | 0.1 |
| In situ | 22.2 | 47.6 | **30.1** | 0.1 |
| Normal gland | 20.8 | 7.7 | 0.0 | **71.5** |

As on Validation (Section 9), In situ is the weakest class: 30% of its pixels are found and 48% are called Invasive.

## 2. Week 1 (stages 1–9, 12/4–12/5, 72 runs)

Plan: [scripts/plan.py](../scripts/plan.py). Three model families: SegFormer MiT-B2 (`sf2`, the B3 baseline), UPerNet + ConvNeXt-Small (`cnx`) and UPerNet + Phikon-v2 (`pfm`).

| Decision | Result |
|---|---|
| Encoder LR (stage 1) | cnx 5e-5 (stable mIoU 0.471 vs 0.470 at 1e-4, 0.446 at 2e-4); pfm 5e-5 (0.507 vs 0.492 at 2e-5, 0.484 at 1e-5) |
| Seed noise | σ = 0.0164 from 3 seeds of the control recipe |
| Single-change screening (stage 2, one seed, threshold 0.0164) | cnx: only Lovász passed (+0.0164); class-aware sampling +0.012, geometric aug −0.020. pfm: nothing passed (ROI crops −0.063, sampling −0.025) |
| Full recipe vs recipe of screening winners (stage 3) | cnx: winners (EMA + Lovász) 0.450 vs full 0.425. pfm: winners (EMA) 0.499 vs full 0.494. sf2: full recipe 0.464 |
| 1024 px ROI context (stage 4, one seed) | cnx 0.464 vs 0.450 at the same recipe (+0.014, below threshold); pfm 0.478 vs 0.499 (−0.021) |
| Fine-tuning and distillation (stage 7) | pfm fine-tune 0.511 (best single model of week 1; parent 0.492). Distillation did not clearly help (pfm 0.501, cnx 0.443/0.467, sf2 0.466) |

Ensembles (greedy selection on Validation, pooled mIoU):

| Ensemble | Members | mIoU | Class bias |
|---|---|--:|---|
| `ens_a` | 2 pfm + 1 sf2 + 1 cnx (stage-3 full recipes) | 0.573 | dropped (held-out −0.033) |
| `ens_b` (END) | 5 pfm | 0.569 | dropped (held-out −0.028) |

Main lesson: every model peaks early. Phikon-v2 runs of 30–45 epochs reached their best epoch between epochs 1 and 12, most by epoch 6. Week 2 therefore used short schedules and 3 seeds per option.

## 3. Week 2 (stages 10–17, 12/7–12/8, 86 runs)

Plan: [scripts/plan_w2.py](../scripts/plan_w2.py) (`PLAN=w2`). All comparisons use 3-seed means of stable mIoU, threshold 0.0134.

**Training length.** Rule: take the best setting, or the shortest one within 0.005 of it.

| Model | Settings (LR / epochs → stable mIoU) | Chosen |
|---|---|---|
| pfm | 5e-5/6: 0.509, 5e-5/10: 0.507, 5e-5/15: 0.505, 1e-4/10: 0.513 | 5e-5, 6 epochs |
| cnx | 5e-5/15: 0.465, 5e-5/25: 0.466 | 5e-5, 15 epochs |
| sf2 | 1e-4/25: 0.482 | 1e-4, 25 epochs |

**Recipe options.** No option cleared the threshold, so every model kept its base recipe.

| Model | Reference | Options (Δ vs reference) |
|---|--:|---|
| pfm, components | base 0.509 | HED +0.003, all combined +0.002, ROI crops −0.000, Lovász −0.001, adapter −0.003, sampling −0.007, ROI crops + sampling −0.013 |
| pfm, context and In situ | recipe 0.515 | 512 ROI crops +0.003, In situ oversampling 50% +0.001, In situ class weight 3 −0.006, 1024 px context −0.010 |
| cnx, context | recipe 0.476 | 1024 px context −0.001, 512 ROI crops −0.014 |
| cnx, components (P1, trained only) | base 0.461 | weighted CE +0.014, HED +0.009, Dice +0.001, sampling −0.000, ROI crops −0.003 |
| pfm, regularisation (P2, trained only) | base 0.509 | drop path 0.2 +0.002, freeze 12 blocks +0.002, layer decay 0.75 −0.009 |

CNX was not part of any final ensemble, so the P1 weighted-CE result (just above the threshold) was not followed up.

**Context trades classes.** [evaluation.md](evaluation.md), Section 7, has the full panel. 1024 px context raises In situ IoU (+0.065) and finds more In situ regions, but lowers Normal gland IoU (−0.085). The two cancel in mIoU.

**Ensembles.** `ens_w2a` (after P0) and `ens_w2b` (END) chose the same 2 members (Section 5.1): mIoU 0.582 with the class bias.

## 4. Week 3 (stages 20–22, 12/8, 18 runs)

Plan: [scripts/plan_w3.py](../scripts/plan_w3.py) (`PLAN=w3`). Week 3 tested lower input resolution for In situ, as HookNet suggests, and HW2-style fine-tuning on ×1.5 upscaled input. `data.scale` sets the model's input resolution relative to native. At 0.5, a 512 px crop shows 1024 native pixels. At 0.25, a 384 px crop shows 1536.

These decisions compare **3-seed means of each run's best inference mode** (pooled mIoU of saved predictions), not stable mIoU.

| Model | Setting | mIoU | IoU In situ | Δ mIoU vs reference |
|---|---|--:|--:|--:|
| sf2 | week-2 recipe (reference) | 0.504 | 0.175 | |
| sf2 | scale 0.5 | **0.529** | 0.190 | **+0.025** (passes 0.0134) |
| sf2 | scale 0.25 | 0.475 | 0.163 | −0.029 |
| pfm | week-2 recipe (reference) | 0.515 | 0.055 | |
| pfm | 512 ROI crops | 0.518 | 0.096 | +0.003 |
| pfm | scale 0.5 | 0.497 | 0.125 | −0.018 |
| pfm | scale 0.25 | 0.413 | 0.164 | −0.102 |
| pfm | fine-tune 3 epochs at ×1.5 (768 px crop, LR 2.5e-5) | 0.510 | 0.089 | −0.005 |
| pfm | fine-tune 3 epochs at ×1 (control for the above) | 0.513 | 0.049 | −0.002 |

Only SegFormer at scale 0.5 is a real gain, and only with sliding-window inference. Its stable mIoU during training, which uses plain 512 px patches, is lower than the reference. Lower resolution raises In situ IoU for both models, but Phikon-v2 loses more elsewhere.

`ens_w3` chose 4 members:
- SegFormer scale 0.5 seeds 44 and 43, `tta_slide`;
- Phikon-v2 with ROI crops seed 43, `tta`;
- Phikon-v2 with ROI crops and 1024 px context seed 42, `tta`.

It scores 0.577 without a class bias. Its fitted bias failed the held-out check (−0.017 ± 0.048) and was dropped. The publish step compared 0.577 with `ens_w2b`'s 0.582, so `ens_w3` was not published. That comparison is not like for like, because `ens_w2b`'s score includes a bias fitted on Validation. Section 5 redoes it.

## 5. Choosing between `ens_w2b` and `ens_w3`

### 5.1 `ens_w2b`

`ens_w2b` was the final model from 2026-12-08 17:41 (published by the week-2 runner) to 2026-12-12 17:41, when `ens_w4` replaced it (Section 6.3). It is kept in `outputs/final_before_w4`.

| Member | Model | Recipe | Inference |
|---|---|---|---|
| `w_pfm_e6_lr5e-05_base_sd46` | Phikon-v2 ViT-L + UPerNet | 6 epochs, encoder LR 5e-5, base recipe, final.pt | `tta` |
| `w_sf2_e25_lr0.0001_geo+hed+lovasz+ls+roicrop+samp_sd44` | SegFormer MiT-B2 | 25 epochs, LR 1e-4, full recipe, final.pt | `tta_slide` |

The two members' probabilities are averaged and a class bias of [0, −0.5, 0, +1.0] (Other, Invasive, In situ, Normal gland) is added to the log-probabilities. The bias was fitted on Validation. It was kept because it gained +0.004 ± 0.027 mIoU on held-out patient halves (20 random splits).

| Metric | Value |
|---|--:|
| mIoU (95% patient-bootstrap CI) | **0.582** (0.487–0.647) |
| IoU Other / Invasive / In situ / Normal gland | 0.819 / 0.681 / 0.193 / 0.635 |
| Tumour Dice | 0.830 |
| In situ→Invasive rate (lower is better) | 0.501 |
| Per-ROI / per-patient mIoU | 0.634 / 0.624 |
| Worst-10% ROI mIoU | 0.297 |
| Boundary F1 (16 px) | 0.471 |
| In situ regions found | 2 of 9 |
| Normal gland regions found | 21 of 29 |
| mIoU by source: TCGA / RUMC / JB | 0.494 / 0.619 / 0.597 |
| Pixel accuracy / kappa | 0.855 / 0.704 |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.118 (+0.006 to +0.199)**, P(Δ ≤ 0) = 0.017 |

The members and the bias were chosen on Validation, so this Validation score is optimistic.

### 5.2 Comparison with `ens_w3`

**Like for like** (paired patient bootstrap, 2000 resamples; Δ = w3 − w2b):

| Condition | w2b | w3 | Δ mIoU (95% CI) | P(Δ ≤ 0) |
|---|--:|--:|--:|--:|
| Neither has a class bias | 0.555 | 0.577 | +0.022 (−0.002 to +0.048) | 0.035 |
| Both have a bias fitted on Validation | 0.582 | 0.588 | +0.006 (−0.010 to +0.029) | 0.295 |

Both CIs include 0. This bootstrap resamples patients but keeps each ensemble's members fixed. Both member sets were chosen on all of Validation, so the luck of member selection is not in the CI.

**Members re-selected on half the patients, scored on the other half** (20 random halves, the same splits as the honest bias check; pixels subsampled 4× per axis):

| Pool | Scored on the selection half | Held-out half, no bias | Held-out half, bias fitted on the selection half | Published members on the held-out half (in-sample) |
|---|--:|--:|--:|--:|
| w2b (46 candidates) | 0.581 ± 0.032 | 0.476 ± 0.054 | 0.489 ± 0.053 | 0.531 ± 0.060 |
| w3 (78 candidates) | 0.593 ± 0.040 | 0.473 ± 0.054 | 0.486 ± 0.056 | 0.548 ± 0.065 |

w3 − w2b on the held-out half:

| Case | Mean | SD | w3 ahead |
|---|--:|--:|--:|
| Re-selected, no bias | −0.004 | 0.034 | 11 of 20 |
| Re-selected, bias fitted on the selection half | −0.002 | 0.031 | 11 of 20 |
| Published members | +0.017 | 0.012 | 19 of 20 |

With selection redone, w3's lead disappears. The published `ens_w3` looks better mainly because its members were picked on the same patients. Its single best candidate shows this: SegFormer scale 0.5 seed 44 (`tta_slide`) scores 0.566, but seeds 42 and 43 score 0.499 and 0.523 (pixels subsampled 2× per axis, as in `ensemble.py build`).

**Weighted combination.** P = a·P_w2b + (1 − a)·P_w3 does not help:
- Without a bias, more w2b only lowers mIoU (a = 0.1: 0.577; 0.5: 0.569; 1.0: 0.556).
- With w2b's bias, a = 0.5 reaches 0.589, but both a and the bias are then fitted on Validation.
- Tuned on one patient half and scored on the other (20 halves), with members fixed:

| Variant | Held-out mIoU |
|---|--:|
| w3 | 0.549 |
| Equal union of the 6 members | 0.547 |
| Tuned a | 0.546 |
| w2b, bias refit | 0.535 |
| Tuned a + bias | 0.533 |

None of these is clearly above the others once selection is taken into account.

**Other metrics** (flags only; they do not override mIoU):

- Without a bias, w3 is better on In situ:
  - IoU +0.072 (0.000 to +0.159);
  - In situ→Invasive rate −0.091 (−0.215 to −0.004);
  - In situ regions found: 3 of 9, against 1.
- Without a bias, w3 is also better on per-ROI mIoU (+0.021), per-patient mIoU (+0.021) and boundary F1 (+0.027). All three CIs exclude 0.
- With a bias, w3 is worse on Normal gland IoU, −0.031 (−0.066 to −0.007), and better on Tumour Dice, +0.005 (+0.001 to +0.010).

**Decision (2026-12-09): keep `ens_w2b`.** Under Section 5.4 this is "no clear difference". The reference stays, and it is also the simpler ensemble: 2 members against 4. w3's In situ gain goes into the error analysis.

## 6. Week 4 (stages 30–35, 12/10–12/12, 18 runs)

Plan: [scripts/plan_w4.py](../scripts/plan_w4.py) (`PLAN=w4`). Week 4 replaced Phikon-v2 with four larger pathology foundation models (PFMs). Each one took Phikon-v2's week-2 recipe unchanged, so the comparison is between encoders:

- UPerNet decoder on four ViT blocks at the same relative depths as Phikon-v2's 5/11/17/23 of 24;
- 512 px crops, D4 flips and rotations only, cross-entropy;
- 6 epochs, batch 16, encoder LR 5e-5, decoder LR × 10, layer decay 0.85 (scaled to the block count), weight decay 0.05, warmup 200 steps, gradient clipping 1.0, bf16, EMA 0.999, gradient checkpointing;
- each model's own input mean and std (`model.input_norm: model`);
- final.pt scored with `tta` (softmax average over the 8 D4 flips and rotations).

| Model | Code | Architecture | Params | Layers used | Config | Licence |
|---|---|---|--:|---|---|---|
| Phikon-v2 (Owkin), reference | `pfm` | ViT-L/16 | 0.3B | 5, 11, 17, 23 | [pfm.yaml](../configs/base/pfm.yaml) | see the [model card](https://huggingface.co/owkin/phikon-v2) |
| H-optimus-0 (Bioptimus) | `hopt0` | ViT-g/14 | 1.1B | 9, 19, 29, 39 | [pfm_hopt0.yaml](../configs/base/pfm_hopt0.yaml) | Apache-2.0, gated |
| UNI2-h (Mahmood Lab) | `uni2h` | ViT-H/14, 8 register tokens | 0.68B | 5, 11, 17, 23 | [pfm_uni2h.yaml](../configs/base/pfm_uni2h.yaml) | CC-BY-NC-ND 4.0, gated |
| Virchow2 (Paige) | `vir2` | ViT-H/14, 4 register tokens | 0.63B | 7, 15, 23, 31 | [pfm_vir2.yaml](../configs/base/pfm_vir2.yaml) | CC-BY-NC-ND 4.0, gated |
| Hibou-L (HistAI) | `hibou` | ViT-L/14, register tokens | 0.3B | 5, 11, 17, 23 | [pfm_hibou.yaml](../configs/base/pfm_hibou.yaml) | Apache-2.0, gated |

Patch-14 models pad the 512 px input to 518 px (37 × 37 tokens). H-optimus-0 did not fit in 32 GB at batch 16, so its EMA weights live in CPU memory (`train.ema_device: cpu`) and each optimizer step accumulates two batches of 8: the same 16 images per step and the same schedule. Training took 15 min per run for Hibou-L, 25 min for UNI2-h and Virchow2, and 49 min for H-optimus-0 (10.6 GPU hours for the 18 runs).

The 3 seeds ran in 3 stages (30, 34, 35; one seed of every model per stage), so each stage could be scored before the next one trained.

### 6.1 Encoder screen (3 seeds, `tta`)

| Model | mIoU (3-seed mean) | Seeds 42 / 43 / 44 | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland | Δ vs Phikon-v2 |
|---|--:|---|--:|--:|--:|--:|--:|
| **H-optimus-0** | **0.592** | 0.603 / 0.578 / 0.596 | 0.816 | 0.693 | 0.176 | 0.684 | **+0.077** |
| **UNI2-h** | **0.592** | 0.582 / 0.618 / 0.575 | 0.810 | 0.684 | 0.192 | 0.680 | **+0.077** |
| Hibou-L | 0.540 | 0.550 / 0.536 / 0.535 | 0.812 | 0.657 | 0.099 | 0.592 | +0.025 |
| Virchow2 | 0.529 | 0.527 / 0.534 / 0.526 | 0.815 | 0.674 | 0.138 | 0.489 | +0.014 |
| Phikon-v2 (reference) | 0.515 | 0.523 / 0.515 / 0.507 | 0.806 | 0.670 | 0.055 | 0.528 | |

All four beat Phikon-v2 by more than the 3-seed threshold (0.0134). H-optimus-0 and UNI2-h are tied and well ahead of the rest. Almost all of their gain is in the two rare classes: In situ IoU rises from 0.055 to 0.18–0.19 and Normal gland from 0.53 to 0.68. Other and Invasive barely move. Week 3's best single model, SegFormer at scale 0.5 (0.529), is beaten by H-optimus-0, UNI2-h and Hibou-L, and tied by Virchow2.

### 6.2 Recipe changes on the best encoder (stage 31)

Stage 31 retried the two options that had helped In situ in weeks 2 and 3, on H-optimus-0 (the runner's pick by 0.0005):

| H-optimus-0 recipe | mIoU (3 seeds) | IoU In situ | Δ vs base |
|---|--:|--:|--:|
| base (reference) | 0.592 | 0.176 | |
| 512 ROI crops (`roicrop`) | 0.597 | 0.200 | +0.005, within noise |
| 512 ROI crops + In situ oversampling 50% (`roicrop_is50`) | 0.585 | 0.178 | −0.007, within noise |

Neither clears the threshold, so the base recipe stays. ROI crops again raise In situ IoU a little (+0.024) without moving mIoU.

### 6.3 `ens_w4` and the switch of the final model

Stage 32 built `ens_w4` by greedy selection over a pool of 60 candidates (run × inference mode): the week-2 pool, every week-4 run, and the 10 best other runs. It chose one UNI2-h and one H-optimus-0 run, both seed 43 (Section 1): 0.625 without a bias.

Stage 33 (`scripts/decide_final.py`) replaced `outputs/final` only if `ens_w4` passed two checks against the current final (`ens_w2b`). Both passed:

| Check | Result | Rule |
|---|---|---|
| A. Like for like: neither has a class bias, paired patient bootstrap | `ens_w2b` 0.555 → `ens_w4` 0.625; Δ **+0.070 (+0.010 to +0.131)** | CI excludes 0: **pass** |
| B. Pools re-selected on half the patients, scored on the other half (20 halves, pixels subsampled 4×, no bias) | `ens_w2b` pool 0.476 → `ens_w4` pool 0.553; gain **+0.077 ± 0.046**, ahead in 19 of 20 | mean gain > 0: **pass** |

Check B answers the problem found in Section 5: `ens_w3` looked better only because its members were picked on the same patients. `ens_w4`'s pool stays ahead when selection is redone on other patients.

Per class (check A): Normal gland +0.173 (+0.068 to +0.290), In situ +0.098 (−0.065 to +0.299), Invasive +0.007 and Other +0.004 (CIs include 0).

## 7. Week 5 (stages 40–48, 12/16–12/17, 18 runs)

Plan: [scripts/plan_w5.py](../scripts/plan_w5.py) (`PLAN=w5`). Week 5 was queued on 2026-12-16, after the Test run (Section 1.1). Its models can therefore be compared on Validation only, and its final-model check ran as a report only (`scripts/decide_final.py --dry-run`): `outputs/final` stays `ens_w4` whatever the result. It ran from 2026-12-16 15:28 to 2026-12-17 00:51 (9.4 GPU hours) with no failures other than the expected out-of-memory first attempts described in Section 7.2. On 2026-12-17, after access to CONCH and Prov-GigaPath was granted, the same command ran again from 02:03 to 04:49 (2.8 GPU hours, no failures). It trained only their 6 runs, then rebuilt `ens_w5` and redid its check (Section 7.3).

Week 5 had two parts: four more pathology foundation models, screened like week 4, and a larger field of view for the best week-4 encoder. Three of the four models ran. All but Midnight-12k are gated. On 12/16 the Hugging Face account had no access to them (HTTP 403), so the first run left them out (decision `w5_missing`). CONCH and Prov-GigaPath joined in the 12/17 rerun. H-optimus-1 still waits for Bioptimus to review the request by hand (Section 13).

| Model | Code | Architecture | Params | Layers used | Config | Licence | Ran |
|---|---|---|--:|---|---|---|---|
| Midnight-12k (kaiko.ai) | `midnight` | ViT-g/14 (DINOv2 giant), self-supervised on 12k TCGA slides | 1.1B | 9, 19, 29, 39 | [pfm_midnight.yaml](../configs/base/pfm_midnight.yaml) | MIT | yes |
| CONCH (Mahmood Lab) | `conch` | ViT-B/16 image tower of a vision-language model | 86M | 2, 5, 8, 11 | [pfm_conch.yaml](../configs/base/pfm_conch.yaml) | CC-BY-NC-ND 4.0, gated | yes (12/17) |
| Prov-GigaPath (Microsoft) | `gigapath` | ViT-g/16 tile encoder | 1.1B | 9, 19, 29, 39 | [pfm_gigapath.yaml](../configs/base/pfm_gigapath.yaml) | Apache-2.0, gated | yes (12/17) |
| H-optimus-1 (Bioptimus) | `hopt1` | ViT-g/14 | 1.1B | | [pfm_hopt1.yaml](../configs/base/pfm_hopt1.yaml) | CC-BY-NC-ND 4.0, gated | no access yet (manual review) |

TCGA is one of our three sources. Midnight-12k's pretraining used TCGA slides without our labels, as Phikon-v2's did.

### 7.1 New encoder screen (stages 40–42 and 46–48, 3 seeds, `tta`)

The three encoders took week 4's recipe unchanged (Section 6). The two 1.1B ones used H-optimus-0's memory settings: EMA weights in CPU memory and two batches of 8 per optimizer step. Each run trained for 53 minutes (Midnight-12k), 39 minutes (Prov-GigaPath, 28.3 GB) or 4 minutes (CONCH, 8.9 GB).

| Model | mIoU (3-seed mean) | Seeds 42 / 43 / 44 | IoU Other | IoU Invasive | IoU In situ | IoU Normal gland | Δ vs Phikon-v2 |
|---|--:|---|--:|--:|--:|--:|--:|
| H-optimus-0 (week 4) | 0.592 | 0.603 / 0.578 / 0.596 | 0.816 | 0.693 | 0.176 | 0.684 | +0.077 |
| UNI2-h (week 4) | 0.592 | 0.582 / 0.618 / 0.575 | 0.810 | 0.684 | 0.192 | 0.680 | +0.077 |
| **Midnight-12k** | **0.533** | 0.535 / 0.529 / 0.535 | 0.811 | 0.684 | 0.139 | 0.498 | **+0.018** |
| Virchow2 (week 4) | 0.529 | 0.527 / 0.534 / 0.526 | 0.815 | 0.674 | 0.138 | 0.489 | +0.014 |
| **Prov-GigaPath** | **0.518** | 0.532 / 0.513 / 0.508 | 0.805 | 0.653 | 0.090 | 0.523 | **+0.003** |
| Phikon-v2 (reference) | 0.515 | 0.523 / 0.515 / 0.507 | 0.806 | 0.670 | 0.055 | 0.528 | |
| **CONCH** | **0.509** | 0.499 / 0.518 / 0.510 | 0.807 | 0.654 | 0.080 | 0.495 | **−0.006** |

Midnight-12k beats Phikon-v2 by more than the threshold (0.0134), but it is 0.059 below UNI2-h and H-optimus-0, at Virchow2's level. Its Invasive and Other IoU match theirs. The gap is in Normal gland (0.498 against 0.68) and In situ (0.139 against 0.18–0.19). Pretraining on TCGA did not help TCGA In situ much: 0.053 (3-seed mean), against 0.012 for UNI2-h and 0.024 for H-optimus-0.

CONCH and Prov-GigaPath are within the threshold of Phikon-v2 (−0.006 and +0.003, decision `w5_screen`) and 0.07–0.08 below UNI2-h and H-optimus-0. Both are lower than Phikon-v2 on Invasive (0.65 against 0.67) and only slightly higher on In situ (0.08–0.09 against 0.055). Their TCGA In situ IoU is 0.017 and 0.044. Prov-GigaPath varies the most across seeds (0.508 to 0.532). Of the eight pathology encoders of weeks 4 and 5, only UNI2-h and H-optimus-0 stand out, and size does not explain it: both 1.1B encoders of week 5 score below the 0.68B UNI2-h.

### 7.2 Larger field of view on UNI2-h (stage 43)

The runner picks the encoder with the best 3-seed mean, and the smaller encoder when two are within the threshold. H-optimus-0 (0.5921) and UNI2-h (0.5916) tie, so stage 43 used UNI2-h, which trains in half the time (decision `w5_best`). The 12/17 rerun did not change this choice, so stage 43 had nothing new to run. Three recipes, 3 seeds each, all predicted with `tta` and `tta_slide`:

- `roicrop512`: 512 px ROI crops, the matched reference for `c1024` (week 4's stage 31 tested the same recipe on H-optimus-0);
- `c1024`: 1024 px ROI crops at native resolution, so the model sees a whole duct more often;
- `frzad`: the whole encoder frozen, with the CNN adapter, on the base recipe. Its reference is UNI2-h's week-4 runs.

| UNI2-h recipe | mIoU `tta` (3 seeds) | Seeds 42 / 43 / 44 | IoU In situ | IoU Normal gland | TCGA In situ IoU | mIoU `tta_slide` | Δ vs reference | Training per run |
|---|--:|---|--:|--:|--:|--:|--:|--:|
| base (week 4, reference for `frzad`) | 0.592 | 0.582 / 0.618 / 0.575 | 0.192 | 0.680 | 0.012 | | | 25 min |
| `roicrop512` (reference for `c1024`) | 0.591 | 0.589 / 0.587 / 0.599 | 0.191 | 0.685 | 0.044 | 0.487 | | 24 min |
| **`c1024`** | **0.597** | 0.602 / 0.597 / 0.593 | **0.290** | 0.604 | 0.130 | 0.556 | +0.006, within noise | 58 min |
| `frzad` | 0.578 | 0.579 / 0.579 / 0.575 | 0.176 | 0.684 | 0.081 | 0.497 | −0.014, worse | 8 min |

- **1024 px crops trade Normal gland for In situ.** In situ IoU rises by 0.099 (0.191 to 0.290), and TCGA In situ from 0.044 to 0.130. Normal gland falls by 0.081, so mIoU moves only +0.006, within noise. Week 2's 1024 px context on Phikon-v2 showed the same trade, with smaller steps (In situ +0.065, Normal gland −0.085; Section 3).
- **A frozen encoder costs accuracy.** Training is three times faster, but mIoU drops by 0.014 (Invasive IoU 0.648 against 0.684).
- **`tta` beats `tta_slide` for every run**, also for the 1024 px model (0.597 against 0.556), as for the encoders of weeks 2–4.
- `c1024` ran out of GPU memory at batch 8 on the first attempt of each seed (exit 3). The runner's rule retried it at batch 4 with 2 accumulation steps: the same 8 images per optimizer step, at 27.4 GB.

### 7.3 `ens_w5` and the final-model check (stages 44–45)

Stage 44 built `ens_w5` by greedy selection over 69 candidates: the week-2 pool, every week-4 and week-5 run, and the 10 best other runs. It kept both `ens_w4` members and added two UNI2-h week-5 runs, `c1024` seed 42 and `frzad` seed 43, all with `tta`. The fitted class bias, [0, −0.25, 0.5, 0.25], lost 0.016 ± 0.022 mIoU on held-out patient halves, so it was dropped. The 12/17 rerun rebuilt `ens_w5` over 75 candidates, adding the 6 CONCH and Prov-GigaPath runs. Greedy selection picked the same four members, so the numbers below did not change. `results/ensembles/ens_w5/` and `results/decide_w5/` hold the rebuild; the first build stays on the GPU machine in `outputs/ens_w5_1217` and `outputs/decide_w5_1217`.

| Metric | `ens_w4` (final) | `ens_w5` |
|---|--:|--:|
| mIoU (95% patient-bootstrap CI) | 0.625 (0.528–0.698) | 0.630 (0.525–0.711) |
| IoU Other / Invasive / In situ / Normal gland | 0.816 / 0.693 / 0.227 / 0.764 | 0.818 / 0.694 / 0.259 / 0.747 |
| In situ IoU by source: TCGA / RUMC / JB | 0.010 / 0.598 / 0.468 | 0.034 / 0.610 / 0.672 |
| In situ→Invasive rate (lower is better) | 0.533 | 0.494 |
| mIoU by source: TCGA / RUMC / JB | 0.515 / 0.731 / 0.736 | 0.508 / 0.725 / 0.789 |

Stage 45 ran week 4's two checks (Section 6.3) as a report only:

| Check | Result | Rule |
|---|---|---|
| A. Like for like: neither has a class bias, paired patient bootstrap | `ens_w4` 0.625 → `ens_w5` 0.630; Δ **+0.004 (−0.014 to +0.023)** | CI includes 0: **fail** |
| B. Pools re-selected on half the patients, scored on the other half (20 halves, pixels subsampled 4×, no bias) | `ens_w4` pool 0.553 → `ens_w5` pool 0.558; gain **+0.006 ± 0.028**, ahead in 14 of 20 | mean gain > 0: **pass** |

Per class (check A): In situ +0.032 (−0.006 to +0.092) and Normal gland −0.018 (−0.062 to +0.001). Other and Invasive change by less than 0.002. The verdict is "keep final; no clear difference", so `ens_w4` would have stayed even without `--dry-run`. `ens_w5` was not run on Test (Section 12).

### 7.4 Adding `c1024` to `ens_w4` (2026-12-17, after week 5)

`ens_w5` took one `c1024` seed. This check asks whether the 1024 px view helps `ens_w4` when it is added in other ways. It mixes the saved `tta` Validation probabilities of the two `ens_w4` members (UNI2-h and H-optimus-0, seed 43) with the three `c1024` runs in fixed ways, and scores each like check A: no class bias, paired patient bootstrap against `ens_w4` (2000 resamples). The matched controls add the three `roicrop512` runs instead (the same recipe at 512 px), so that a gain from more members is not taken for a gain from the larger view. Probabilities are averaged and rounded to uint8 as in `scripts/ensemble.py`. The script reproduces `ens_w4` (0.6254) and `ens_w5` (0.6296) exactly. It ran on the CPU from saved predictions in 3.5 minutes. No model was trained, and `outputs/` and Test were not touched.

| Added to `ens_w4` | mIoU | Δ mIoU vs `ens_w4` (95% CI) | IoU In situ | IoU Normal gland | Δ In situ | Δ Normal gland | In situ→Invasive | In situ IoU TCGA / RUMC / JB |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| none (`ens_w4`) | 0.625 | | 0.227 | 0.764 | | | 0.533 | 0.010 / 0.598 / 0.468 |
| `c1024` seed 42 and `frzad` seed 43 (= `ens_w5`) | 0.630 | +0.004 (−0.014 to +0.023) | 0.259 | 0.747 | +0.032 | −0.018 | 0.494 | 0.034 / 0.610 / 0.672 |
| `c1024` seed 42 | 0.629 | +0.004 (−0.011 to +0.021) | 0.261 | 0.741 | +0.034 | −0.023 | 0.490 | 0.033 / 0.619 / 0.666 |
| `c1024` seeds 42–44, one vote each | 0.618 | −0.008 (−0.036 to +0.014) | 0.277 | 0.678 | +0.049 | −0.086 | 0.458 | 0.073 / 0.641 / 0.587 |
| `c1024` seeds 42–44 averaged, one vote | 0.623 | −0.003 (−0.020 to +0.010) | 0.260 | 0.715 | +0.033 | −0.049 | 0.491 | 0.034 / 0.619 / 0.615 |
| `c1024` seeds 42–44 averaged, In situ channel only | 0.625 | 0.000 (−0.008 to +0.007) | 0.248 | 0.742 | +0.021 | −0.022 | 0.507 | 0.014 / 0.611 / 0.633 |
| control: `roicrop512` seed 42 | 0.610 | −0.015 (−0.041 to −0.001) | 0.190 | 0.747 | −0.038 | −0.018 | 0.574 | 0.008 / 0.612 / 0.066 |
| control: `roicrop512` seeds 42–44, one vote each | 0.607 | −0.018 (−0.044 to −0.002) | 0.189 | 0.737 | −0.038 | −0.027 | 0.571 | 0.011 / 0.604 / 0.081 |
| control: `roicrop512` seeds 42–44 averaged, one vote | 0.613 | −0.012 (−0.038 to +0.001) | 0.193 | 0.755 | −0.035 | −0.009 | 0.569 | 0.011 / 0.604 / 0.086 |

- **No combination beats `ens_w4`.** The best, `c1024` seed 42 alone, gains +0.004 with a CI that includes 0, as `ens_w5` does. Stage 44's greedy selection picked that seed on Validation. Adding all three seeds loses 0.008, and their average loses 0.003.
- **In situ is always paid for with Normal gland.** Every `c1024` combination raises In situ IoU by 0.02–0.05 and lowers Normal gland by 0.02–0.09. More weight on `c1024` moves both further: with all three seeds, In situ changes by +0.049 (−0.005 to +0.107) and Normal gland by −0.086 (−0.211 to −0.020). Adding `c1024` to the In situ channel only can move pixels into In situ and nowhere else, so its Normal gland loss (−0.022) means that true Normal gland pixels became In situ. Its mIoU stays at 0.625.
- **The 1024 px view adds information that the 512 px runs do not.** The `roicrop512` controls lose 0.012–0.018 (two of the three CIs exclude 0) and lower In situ IoU, mostly on JB (0.468 to below 0.09). The `c1024` combinations raise JB In situ to 0.59–0.67 and lower the In situ→Invasive rate from 0.533 to 0.46–0.51. TCGA In situ stays at 0.073 or below in every combination (Section 9).
- **Tuning the weight does not help.** The sweep uses P = (UNI2-h + H-optimus-0 + w × the mean of the three `c1024` runs) / (2 + w), with w in {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3}. On all of Validation the best is w = 0.25 (0.6263, +0.001). mIoU then falls as w grows, to 0.618 at w = 2 and 3, while In situ IoU rises from 0.227 to 0.277. When w is chosen on half the patients and scored on the other half (20 halves, as in check B), the tuned ensemble loses 0.005 ± 0.009 against `ens_w4` and is ahead in 4 of 20 halves. The chosen w jumps between 0 (7 halves) and 3 (4 halves). The `roicrop512` control loses 0.002 ± 0.005 and is ahead in 0 of 20; it picks w = 0 in 18 halves.

`ens_w4` stays. The 1024 px view helps In situ, but mixing it in after training cannot keep Normal gland. That has to come from training itself (Section 13).

## 8. Against the control (Validation)

Paired patient bootstrap against the mean of the 3 control seeds:

| Version | mIoU | Δ mIoU (95% CI) | P(Δ ≤ 0) |
|---|--:|--:|--:|
| `ens_w4` without bias (**final**) | 0.625 | +0.161 (+0.069 to +0.228) | < 0.001 |
| `ens_w2b` with bias (final until 12/12) | 0.582 | +0.118 (+0.006 to +0.199) | 0.017 |
| `ens_w2b` without bias | 0.555 | +0.091 (+0.004 to +0.153) | 0.019 |
| `ens_w3` without bias (as built) | 0.577 | +0.112 (+0.012 to +0.193) | 0.013 |
| `ens_w3` with bias | 0.588 | +0.124 (+0.012 to +0.210) | 0.011 |
| Control (3 seeds) | 0.471 / 0.466 / 0.456 | | |

Every version beats the control on Validation. For `ens_w2b` and `ens_w3`, per-ROI and per-patient mIoU gains are +0.08 to +0.11; for `ens_w4` they are +0.137 and +0.147. All their CIs exclude 0.

The control is the best of the three README baselines. On 2026-12-17, B1 (U-Net R34) and B2 (DeepLabV3+ R34) were retrained with the same recipe and seeds 42–44: B1 0.412, B2 0.446, B3 (the control) 0.464, 3-seed means, `best.pt`, `plain`. B3 − B1 is +0.052 (+0.026 to +0.082); B3 − B2 is +0.018 (−0.003 to +0.049). Details: [`results/baselines/`](../results/baselines/).

## 9. Where `ens_w4` still fails

Confusion matrix on Validation (rows: true class; columns: predicted class; % of each row):

| True class | Other | Invasive | In situ | Normal gland |
|---|--:|--:|--:|--:|
| Other | **87.4** | 12.0 | 0.5 | 0.1 |
| Invasive | 11.0 | **88.9** | 0.1 | 0.1 |
| In situ | 21.3 | 53.3 | **25.4** | 0.1 |
| Normal gland | 13.4 | 0.1 | 0.0 | **86.5** |

**In situ is the one class left.** Only 25% of its pixels are found, and 53% are called Invasive. Other, Invasive and Normal gland each reach 86–89%.

**The In situ errors come from TCGA.** In situ IoU by source:

| Source | In situ IoU | Share of Validation In situ pixels |
|---|--:|--:|
| TCGA | 0.010 | 67% (4 patients) |
| RUMC | 0.598 | 23% |
| JB | 0.468 | 10% |
| All (pooled) | 0.227 | |

On RUMC and JB the model segments In situ reasonably well. On TCGA it misses it almost completely, and TCGA holds two-thirds of the In situ pixels, so 4 TCGA patients pull the pooled In situ IoU down to 0.227. The next step should target TCGA In situ (stain and context), not the other classes.

![ens_w4 on RUMC In situ and JB Normal gland ROIs](figures/w4_predictions_good.jpg)

![ens_w4 on two TCGA ROIs with In situ](figures/w4_predictions_tcga_insitu.jpg)

Colours: grey Other, red Invasive, blue In situ, green Normal gland, black ignored. The first figure shows a RUMC In situ ROI (In situ IoU 0.84) and a JB Normal gland ROI (0.92). The second shows two TCGA ROIs where In situ is predicted as Invasive or Other (In situ IoU 0.00 and 0.001).

### 9.1 Whole ROIs (stitched)

The course asks for predictions shown on whole ROIs. [`scripts/stitch_rois.py`](../scripts/stitch_rois.py) places the saved 512 px patch predictions at their manifest coordinates. Grid cells without a patch and the padding past the ROI edge stay 255. The script reads saved predictions only and runs no model. The Test figures below are therefore not a second Test run: they show the predictions made once on 2026-12-16.

Checks, on both splits:
- the stitched ground truth equals the provided full-ROI masks in all 46 Validation and 43 Test ROIs;
- every valid pixel has a prediction;
- the pooled scores reproduce `scripts/evaluate.py`.

| | Validation (46 ROIs) | Test (43 ROIs) |
|---|--:|--:|
| `ens_w4`: pooled mIoU / mean per-ROI mIoU | 0.625 / 0.689 | 0.565 / 0.699 |
| Control seed 42: pooled mIoU / mean per-ROI mIoU | 0.471 / 0.570 | 0.483 / 0.655 |
| ROIs where `ens_w4` is above / equal to / below control seed 42 | 32 / 6 / 8 | 23 / 6 / 14 |

Per-ROI mIoU averages the classes that appear in that ROI's truth or prediction. A class absent from the truth but predicted somewhere scores 0, so a small false alarm can pull an ROI down. Example: roi_0126 below scores 0.561, although its In situ IoU is 0.84. ROIs that contain only Other score 1.0 for both models.

Each figure shows, from left to right: the image, the ground truth, `ens_w4`, the control (seed 42, `plain`), and the pixels `ens_w4` gets wrong (magenta). The colours are as above.

![Validation roi_0221, JB, Normal gland](figures/roi_val_0221_normal.jpg)

Validation roi_0221 (JB): `ens_w4` finds the Normal glands (IoU 0.89, ROI mIoU 0.92). The control calls most of them Invasive (ROI mIoU 0.23).

![Validation roi_0126, RUMC, In situ](figures/roi_val_0126_insitu.jpg)

Validation roi_0126 (RUMC): In situ IoU 0.84, against 0.17 for the control. The straight horizontal and vertical edges in both predictions are 512 px patch borders (Section 12).

![Validation roi_0134, TCGA, In situ predicted as Invasive](figures/roi_val_0134_insitu_missed.jpg)

Validation roi_0134 (TCGA): a large In situ region (21% of the ROI) is predicted as Invasive by both models. This is the TCGA In situ failure described above.

![Test roi_0281, TCGA, lowest Test ROI](figures/roi_test_0281_worst.jpg)

Test roi_0281 (TCGA) has the lowest `ens_w4` score on Test. 93% of the ROI is Invasive, but `ens_w4` calls most of it Other: ROI mIoU 0.134, and 76% of the valid pixels are wrong. The control scores 0.566 on it.

The other ROIs are on the GPU machine, in `outputs/final/rois_validation/` and `outputs/final/rois_test/`:
- `figures/`: all 89 figures;
- `pred/ens_w4/`: the full-ROI predictions, as single-channel PNGs with values 0–3 and 255 outside the valid area;
- `summary.csv`: per-ROI scores.

`summary.csv` and `check.json` are also in `results/roi_stitch/` (Section 11). The command for Test:

```bash
python scripts/stitch_rois.py --split test \
    --pred ens_w4=outputs/final/pred_test \
    --pred control_sd42=outputs/t1_sf2_r0_sd42/pred_test_plain \
    --out outputs/final/rois_test
```

For Validation, the control PNGs are the CPU re-prediction of `t1_sf2_r0_sd42` (`plain`) in `~/evalcheck/pred_cpu/`. It scores 0.471, as the GPU run does.

## 10. Comparison with the other branches

On 2026-12-16 the repository has five other experiment branches. None is merged into `main`. This section compares their best entries with `ens_w4`, for the report only. The final model was fixed before Test (Section 1.1), and Test is used up, so nothing here changes it.

| Branch | Model | Best entry | Validation mIoU | Test mIoU |
|---|---|---|--:|--:|
| `results-w4` (this page) | UNI2-h + H-optimus-0, 2-model ensemble, `tta` | `ens_w4` | 0.625 | 0.565 |
| `exp/segnext-fusion` | 7-model ensemble (Section 10.3) | `N_final_v3_ensemble` | 0.628 | 0.596 |
| `exp/b3-mods-v2` | SegFormer MiT-B2 (B3) + class-aware sampling + HED, with the settings of `b2_m13_samp_hed` | `m1m3_b2recipe`, 3 seeds | 0.514 | — |
| `exp/b3` | SegFormer MiT-B2 + CE + Dice + HED | `b3_m2_m3`, seed 42 | 0.505 | — |
| `b2-experiments` | DeepLabV3+ R34 (B2) + class-aware sampling + HED | `b2_m13_samp_hed`, 3 seeds | 0.481 | — |
| `b1-experiments` | U-Net R34 (B1) + class-aware sampling + HED + colour jitter | `ud4`, seed 42 | 0.475 | — |
| Control | SegFormer MiT-B2, B3 recipe | `t1_sf2_r0`, 3 seeds | 0.464 | 0.486 |

For the four `b` branches the number is the best-epoch Validation mIoU from training (the mean over seeds where there are 3). `b1-experiments` reports numbers from the training log only. The other three also scored saved predictions (best epoch, `plain`) with `scripts/evaluate.py`; Section 10.2 uses those. Only `results-w4` and `exp/segnext-fusion` have Test scores, and they were made differently (Section 10.3).

### 10.1 Is the comparison like for like?

- **Same pixels.** In the confusion matrices saved by `exp/segnext-fusion`, the ground-truth pixel count of every class equals ours on both splits (Validation 144,239,542 pixels, Test 144,221,316). The `b` branches use this repository's data code and `scripts/evaluate.py` from `main`, so they score the same pixels.
- **Same formulas.** `exp/segnext-fusion` sums the confusion matrix over all valid pixels before it averages the 4 classes. Its per-ROI mIoU leaves out a class that is absent from both truth and prediction. Both match `src/evaluation.py`. Section 10.3 recomputes its metrics from its confusion matrices with our formulas, and the results match the numbers in its README.
- **Not the same kind of entry.** The `b` branches report single models without TTA. `ens_w4` and `exp/segnext-fusion` are ensembles with TTA. The tables compare each branch's best final entry, not recipes.

### 10.2 Against the U-Net, DeepLabV3+ and SegFormer branches (Validation)

The middle column is the best value of each metric over all entries of the four `b` branches. Where a branch reports a metric only as a Δ against its own baseline, the Δ is added to that baseline. `b1-experiments` appears only where it reports the metric.

| Metric | Best in the `b` branches | Entry | `ens_w4` |
|---|--:|---|--:|
| mIoU | 0.514 | `exp/b3-mods-v2` `m1m3_b2recipe` | **0.625** |
| IoU Other | 0.803 | `exp/b3` `b3_m1_m2_m3` | **0.816** |
| IoU Invasive | 0.657 | `exp/b3` `b3_m2_m3` | **0.693** |
| IoU In situ | 0.173 | `exp/b3` `b3_m2_m3` | **0.227** |
| IoU Normal gland | 0.483 | `b2-experiments` `b2_m13_samp_hed` | **0.764** |
| Per-ROI mIoU | 0.581 | `exp/b3` `b3_m1_m2` | **0.689** |
| Per-patient mIoU | 0.570 | `exp/b3` `b3_m1_m2` | **0.682** |
| Boundary F1 (16 px) | 0.416 | `exp/b3` `b3_m1_m2` | **0.546** |
| Lesion recall In situ | 0.333 | `exp/b3-mods-v2` `m2m3_ce_dice_hed`; `b2-experiments` `b2_m13_samp_hed` | 0.333 (3 of 9) |
| Lesion recall Normal gland | 0.678 | `exp/b3-mods-v2` `m1m3_b2recipe` | 0.690 (20 of 29) |
| In situ→Invasive rate (lower is better) | **0.455** | `exp/b3-mods-v2` `m1m3_b2recipe` | 0.533 |

`ens_w4` is ahead on every metric but three:

- **Lesion recall, both classes: a tie.** Both sides find 3 of the 9 In situ regions, and 20 against 19.7 of the 29 Normal gland regions.
- **In situ→Invasive rate: three `b` entries are lower.** `m1m3_b2recipe` 0.455, `b2_m13_dice` 0.492 and `b3_m1_sampling` 0.515. All three use class-aware sampling (M1), and in their own branches the same entries lose per-ROI mIoU against their baselines (−0.042 to −0.066). The rate is a flag in [evaluation.md](evaluation.md), Section 5.4, not a deciding metric.

### 10.3 Against `exp/segnext-fusion`

`N_final_v3_ensemble` (commit `6263cd7`, 2026-12-14) averages the probabilities of 7 models with equal weights. Each member is one seed at its best Validation epoch. No weight or threshold was fitted on Validation; the members were chosen from the branch's Validation entries.

- **With a hierarchical loss and a boundary term:** Kaiko ViT-B/8 (two scales), Midnight-12k ViT-g/14 at 518 px, and ConvNeXt-Large (CLIP). The hierarchical loss adds three binary terms: epithelium vs Other, neoplastic vs benign gland, and In situ vs Invasive (on tumour pixels only).
- **Without it:**
  - Phikon-v2 with a spatial adapter;
  - Phikon-v2 at two scales with ROI crops and stain augmentation;
  - SegNeXt-S with ROI crops and Lovász;
  - ConvNeXt-Base at two scales with ROI crops.

Five members are predicted with sliding-window TTA at two input scales (1.0 and 0.75), the other two at 1.0 only.

Recomputed with our formulas from the confusion matrices and per-ROI scores that both branches saved. Bold marks a lead of at least 0.01 within a split.

| Metric | Validation `ens_w4` | Validation v3 | Test `ens_w4` | Test v3 |
|---|--:|--:|--:|--:|
| mIoU | 0.625 | 0.628 | 0.565 | **0.596** |
| mDice | 0.739 | **0.758** | 0.697 | **0.726** |
| IoU Other | 0.816 | 0.814 | 0.831 | **0.855** |
| IoU Invasive | 0.693 | 0.702 | 0.697 | **0.722** |
| IoU In situ | 0.227 | **0.368** | 0.271 | **0.339** |
| IoU Normal gland | **0.764** | 0.629 | 0.462 | 0.466 |
| In situ→Invasive rate (lower is better) | 0.533 | **0.267** | 0.476 | **0.428** |
| 3-class mIoU (In situ merged into tumour) | **0.768** | 0.720 | 0.675 | **0.696** |
| Tumour Dice | 0.839 | 0.836 | 0.845 | **0.867** |
| Pixel accuracy / kappa | 0.858 / 0.716 | 0.861 / 0.723 | 0.865 / 0.723 | **0.879 / 0.756** |
| Per-ROI mIoU | **0.689** | 0.669 | **0.699** | 0.680 |
| Worst-10% ROI mIoU | **0.334** | 0.307 | 0.281 | **0.302** |
| mIoU by source: TCGA / RUMC / JB | 0.515 / **0.731** / **0.736** | **0.580** / 0.621 / 0.644 | 0.482 / **0.565** / 0.532 | **0.545** / 0.503 / **0.551** |
| In situ IoU on TCGA | 0.010 | **0.385** | 0.336 | **0.415** |
| Δ per-ROI mIoU, `ens_w4` − v3 (paired patient bootstrap) | +0.020 (−0.014 to +0.062) | | +0.018 (−0.013 to +0.051) | |

Some metrics cannot be computed for v3 from what the branch keeps:

- per-patient mIoU, boundary F1 and the lesion metrics need the predictions;
- a paired bootstrap of pooled mIoU needs per-patient confusion matrices, but the branch keeps only pooled and per-source matrices and per-ROI IoUs. The per-ROI bootstrap in the last row resamples patients over the per-ROI mIoUs that both sides saved.

**Reading.**

- **Validation is a tie.** mIoU differs by 0.003. `ens_w4` is ahead on Normal gland (+0.135), 3-class mIoU, RUMC, JB and per-ROI mIoU. v3 is ahead on In situ (+0.141) and on TCGA.
- **On Test, v3 is ahead on nearly every pooled metric.** It leads on mIoU by 0.031, In situ IoU by 0.068, Other and Invasive IoU by 0.025 each, and Tumour Dice by 0.022. `ens_w4` is ahead only on per-ROI mIoU (CI includes 0) and on RUMC.
- **What holds on both splits.** v3 leads on In situ, and on TCGA In situ in particular. `ens_w4` leads on per-ROI mIoU, by about 0.02, with CIs that include 0. `ens_w4`'s Normal gland lead on Validation is gone on Test, because it over-predicts Normal gland on TCGA (Section 1.1).
- **Is the Test gap real?** This is not tested, because the pooled bootstrap is not possible. For scale, the branch's own paired bootstrap on Test gives v3 against its Phikon-v2 + adapter entry +0.032 (−0.013 to +0.087). A gap of this size has a CI that includes 0 there.

**How each Test number was made.**

- `ens_w4` was fixed on 2026-12-12 and run on Test once (Section 1.1).
- v3's members and weights were fixed on Validation before its Test run, as its README states. But the branch reports Test scores for 13 entries from three versions. The v2 ensemble's Test score (0.590) was committed on 2026-12-13, before v3 was built, so v3 was designed with one earlier Test result known.
- The branch's best Test entry, Midnight-12k alone (Test 0.621), scores 0.575 on Validation, below 8 other entries of the branch. It is the best only after Test was seen, so it is not a fair entry for this comparison.

**What it suggests.** The two ensembles fail in different places. `ens_w4` fails on In situ. v3 scores lower per ROI on both splits, and lower on Normal gland on Validation. v3 differs from `ens_w4` in three ways:

- a hierarchical loss with an In situ vs Invasive term;
- TTA at two scales;
- 7 members from 4 encoder families.

The branch does not isolate which of these gives the In situ gain. Its Midnight-12k and Kaiko ViT-B/8 entries alone reach In situ IoU 0.37–0.38 on Validation. The week-4 encoders reach 0.18–0.19 (3-seed means, Section 6.1). Any model built on these ideas can be compared on Validation only (Section 12).

## 11. Files and how to reproduce

`results/` holds the small files behind this page. Predictions and weights are not in git. Weights are kept outside the repository. The checkpoints Test used (the members of `ens_w4` and `ens_w6` and the 3 control seeds) stay on the GPU machine, as do the Test predictions (`outputs/final/pred_test/` for `ens_w6` with the filter, `outputs/final_ens_w6_nofilter/pred_test/` for its 12/18 version, `outputs/final_ens_w4/pred_test/`, `outputs/t1_sf2_r0_sd4X/pred_test_plain/`) and the week-6 Test probabilities (`~/w6/test_outputs`). One checkpoint per run up to week 4 is in a private Hugging Face repository. Weights fine-tuned from UNI2-h or Virchow2 must not be shared (CC-BY-NC-ND 4.0), so neither `ens_w4` nor `ens_w6` can be published as weights. Week-5 and week-6 checkpoints are on the GPU machine only.

| Path | Contents | Made by |
|---|---|---|
| `results/runner/runs.csv` | One row per run (206): stable / best / last mIoU, per-class IoU, epochs, time, memory | `scripts/runner.py` |
| `results/runner/LEADERBOARD.md` | Runs sorted by stable mIoU, and the current ensemble | `scripts/runner.py` |
| `results/runner/decisions.md`, `decisions.json` | Every automatic decision with its numbers | `plan.py`, `plan_w2.py`, `plan_w3.py`, `plan_w4.py`, `plan_w5.py` |
| `results/runner/benchmark.json` | Speed and memory per model family. The Midnight-12k and Prov-GigaPath entries were copied from H-optimus-0 (7.4 images/s), because `benchmark.py` builds no EMA and overstates the 1.1B models | `scripts/benchmark.py` |
| `results/run_configs/*.yaml` | Merged config of each run (paths made relative to the repository) | the planners, via `configs/exp/` |
| `results/ensembles/<name>/` | `ensemble.json` (members, bias, honest bias check, candidate scores) and `metrics_validation.json` for `ens_a`, `ens_b`, `ens_w2a`, `ens_w2b`, `ens_w3`, `ens_w4`, `ens_w5`, `ens_w6` (since 12/19 with `insitu_filter`), `ens_w6_nofilter` (the 12/18 version) (written by hand, Section 14.4), and `final` (= `ens_w6` since 2026-12-18) | `scripts/ensemble.py` |
| `results/evaluation/main_tol16.*` | Full metric panel of 31 sources (9 week-2 option groups × 3 seeds, `ens_w2a`, 3 control seeds), with Kendall τ (evaluation.md, Section 7) | `scripts/evaluate.py` |
| `results/evaluation/control_cpu.json`, `tol4.*`, `tol48.*` | Control panel; boundary F1 at 4 and 48 px | `scripts/evaluate.py` |
| `results/final_w7/` | The final model `ens_w7` (Section 15.4): spec `ensemble.json`, run scripts and logs, `eval_*` panels, `weights_sha256.txt`, `out/metrics_{validation,test}.json`, the per-patch prediction PNGs `out/pred_{validation,test}/` (the course's output format) and the whole-ROI predictions and per-ROI scores `out/rois_{validation,test}/`; `figures/` makes `docs/figures/ens_w7/` | `run_final_w7.sh`, `scripts/ensemble.py`, `scripts/stitch_rois.py` |
| `results/ablation/ablation_m1_m3.*`, `docs/figures/ablation_m1_m3.png` | M1–M3 on the three baselines in one table (README, Ablation study) | `scripts/ablation_table.py` |
| `results/env/pip_freeze_5090.txt` | Exact Python packages of the GPU machine | `uv pip freeze` |
| `results/baselines/` | The three README baselines with 3 seeds each (Section 8): B1 and B2 retrained on 2026-12-17 with the control's recipe, B3 = the control. Configs, `evaluate.py` panel, 3-seed digest with paired bootstrap, example figure, logs | `run_baselines.sh`, `run_score.sh` |
| `results/evaluation/w3_tol16.*`, `w3_vs_w2b.*` | Panel with the week-3 models; first w3-vs-w2b comparison (published versions, not like for like) | `scripts/evaluate.py` |
| `results/final_model/w3_vs_w2b_{nobias,bias}.*`, `vs_control.*` | Section 5 like-for-like comparison and Section 8 | `run_compare.sh` |
| `results/final_model/nested_select.*` | Section 5 re-selection on patient halves | `nested_select.py` |
| `results/final_model/combo_*` | Section 5 weighted combination | `combo_w2b_w3.py`, `run_combo.sh` |
| `results/inference_w4/` | Week-4 `tta` metrics of every week-4 run and of Phikon-v2 seeds 42–44 (per class, per source, bootstrap CI), and `summary.csv` (Section 6.1, 6.2) | `scripts/predict.py` |
| `results/decide_w4/report.md`, `decision.json` | Section 6.3 checks A and B | `scripts/decide_final.py` |
| `results/inference_w5/` | Week-5 `tta` and `tta_slide` metrics of the 18 week-5 runs (per class, per source, bootstrap CI), and `summary.csv` (Section 7.1, 7.2) | `scripts/predict.py` |
| `results/decide_w5/report.md`, `decision.json` | Section 7.3 checks A and B (report only) | `scripts/decide_final.py --dry-run` |
| `results/runner/runner_w5.log` | The week-5 part of the runner log, both starts (12/16 and the 12/17 rerun): every job start and end, and the 3 retried out-of-memory attempts | `scripts/runner.py` |
| `results/evaluation/w4_final_panel.json` | Full metric panel of `ens_w4`, `ens_w2b` and the 3 control seeds, with paired deltas (Section 1) | `scripts/evaluate.py outputs/final outputs/final_before_w4 --baseline t1_sf2_r0_sd4{2,3,4}:best` |
| `results/final_model/w4_error_analysis.{json,py}`, `docs/figures/w4_predictions_*.jpg` | Section 9 confusion matrix, per-source In situ, example ROIs (CPU only, from saved predictions) | `w4_error_analysis.py` |
| `results/test/evaluation_test.json` | Section 1.1: full Test panel of `ens_w4` and the 3 control seeds, with paired deltas | `scripts/evaluate.py outputs/final --split test --final --baseline outputs/t1_sf2_r0_sd4{2,3,4}/pred_test_plain` |
| `results/test/final_metrics_test.json`, `control_sd4X_metrics_test_plain.json` | Test metrics written at prediction time | `scripts/ensemble.py apply`, `scripts/predict.py` (`--final`) |
| `results/test/run_test.sh`, `run.log` | The Test run as executed on 2026-12-16 (each step once, stop at the first failure) and its log | — |
| `results/test/test_error_analysis.{py,json}`, `test_vs_validation.txt`, `digest_test.py` | Section 1.1 confusion matrix, per-source pixels, and Validation-vs-Test digest (CPU only, from saved predictions) | `test_error_analysis.py`, `digest_test.py` |
| `results/branches/compare_branches.{py,txt}` | Section 10.3: `ens_w4` against the `exp/segnext-fusion` ensembles, recomputed from both sides' confusion matrices and per-ROI scores (standard library only) | `git fetch origin exp/segnext-fusion`, then `python results/branches/compare_branches.py` |
| `results/c1024_ens/compare.py`, `results.{md,json}`, `run.log` | Section 7.4: `c1024` and `roicrop512` runs added to `ens_w4` in fixed ways, with bootstrap CIs and the weight sweep on patient halves | `compare.py` (CPU only, from saved `tta` Validation probabilities) |
| `results/roi_stitch/{validation,test}/summary.csv`, `check.json`, `docs/figures/roi_*_*.jpg` | Sections 9.1, 14.5 and 14.6: per-ROI scores of `ens_w6` (with the 12/19 In situ filter, and `ens_w6_nofilter` without it, on both splits), `ens_w4` and control seed 42, stitching checks, pooled scores, example figures | `scripts/stitch_rois.py` (CPU only, from saved patch PNGs) |
| `results/abl2/` | The 2026-12-19 ablations (Section 14.6): `abl2_analysis.py` and `abl2_results.{md,json}`, the queue `run_abl2.sh`, 21 run configs in `configs/`, the decoder test `test_abl2.py`, the In situ filter check `check_filter.py`, and in `prior/` the A1–A4 and B1-branch data checks of other sessions | `results/abl2/run_abl2.sh`, `results/abl2/abl2_analysis.py` |
| `results/w6/` | Week 6 (Section 14): analysis scripts, run scripts and logs, `ms_results.*` (14.2), `w6_results.*` (14.3), `fuse_results.*` (14.4), `test_results.*` and `eval_final_{validation,test}.*` (14.5), unit and alignment tests | the scripts in the folder, run in `~/w6` on the GPU machine |
| `results/test/ens_w6_metrics_test.json` | Test metrics of the 12/18 `ens_w6` (no filter), written at prediction time | `scripts/ensemble.py apply --split test --final --root ~/w6/test_outputs` |
| `results/test/ens_w6_filter_metrics_test.json`, `eval_filter_test_vs_{control,nofilter}.{md,json}`, `run_test_filter.{sh,log}` | Section 14.5: the 2026-12-19 Test run of `ens_w6` with the In situ filter, its full panel against the control and against the 12/18 version, and the script and log as run | `scripts/ensemble.py apply --split test --final --root ~/w6/test_outputs`, then `scripts/evaluate.py` |
| `results/w6/eval_filter_val_vs_{control,nofilter}.{md,json}` | Section 14.5: the same two panels on Validation | `scripts/evaluate.py` |
| `results/k1k2/` | Section 14.7: `ens_w6` combined with the v3 ensemble (K1–K2). `k_combo.py` (12/18 `ens_w6`, no filter) and `k_combo2.py` (with the filter), their reports `k_results.{md,json}` and `k_results_filter.{md,json}`, per-patch confusion matrices `k_cms*.npz`, logs, and `test_alignment.txt` (the Test check of `ens_w6` and v3 alone) | `k_combo.py val`, `k_combo.py check-test`, `k_combo2.py` (CPU only; v3 probabilities from the Release `v3-ensemble-probs`, kept in `~/k123/v3` on the GPU machine) |
| `results/k3/` | Section 14.8: K3, the 52 options with the v3 members (`k3.py`, `k3_results.{md,json}`, confusion matrices `k3_cms.npz`, the member-probability manifest and download script) | `k3.py` (CPU) |
| `results/compare_v3/` | Section 14.8: filtered `ens_w6` against v3 per source and class (`diag_v3.{py,md,json}`) | `diag_v3.py` (CPU) |
| `results/final_cmp/` | Section 14.8: final comparison of `ens_w6` and v3 (`README.md`, `evaluate.py` panels on both splits, stitched ROIs, figures, parameter counts), follow-up F (`filter_v3*.{py,md,json}`) and follow-up H (`hier/`, Section 15.5: configs, `score.{md,json}`, `run.log`) | `run_cmp.sh`, `filter_v3.py`, `filter_v3_test.py` (CPU); `hier/run_hier.sh` (GPU), `hier/score_hier.py` (CPU) |
| `results/slide_check/` | Section 15.1: overlapping windows on the `ens_w4` members (`slide_check.py`, `report.txt`, `results.json`, `score_mix.py`) | `slide_check.py` (GPU, Validation only) |
| `results/slide_ens/` | Section 15.2: the 5 `ens_w6` models with overlapping windows, 24 options (`slide_ens.py`, `score.{md,json}`) | `run_slide_ens.sh` (GPU, Validation only) |
| `results/stain_w7/` | Section 15.3: wider stain augmentation, 4 runs (`make_configs.py`, `configs/`, `score_stain.py`, `score.{md,json}`, `run.log`, augmentation check) | `run_stain.sh` |
| `results/final_w7/` | Section 15.4: `ens_w7` (`ensemble.json`), its Validation rebuild (`run_val_w7.sh`) and its one Test run (`run_final_w7.sh`, `predict_test.py`), the `evaluate.py` panels on both splits and the stitched-ROI scores | `run_final_w7.sh` |

Section 10.2 copies its numbers from the READMEs of the `b` branches (`README.md`; on `exp/b3`, `README_B3.md` and `docs/b3_validation_seed42*`).

The scripts in `results/final_model/` are copies of what ran on the GPU machine. They ran in working directories next to the repository (`~/evalcheck`, `~/evalcheck2`) that link to its `data/` and `outputs/`, so they hold those paths. `w4_error_analysis.py` reads the repository at `~/ML2026-Pathology-Segmentation` and writes to `~/deck_fig`. `results/c1024_ens/compare.py` reads the same repository and writes to `~/c1024_ens`.

To rerun the experiments (each is safe to restart; finished runs are skipped):

```bash
DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh            # week 1 (scripts/plan.py)
PLAN=w2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 2 (scripts/plan_w2.py)
PLAN=w3 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 3 (scripts/plan_w3.py)
PLAN=w4 W4_MODELS=hibou,hopt0,uni2h,vir2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh  # week 4 (scripts/plan_w4.py)
PLAN=w5 W5_MODELS=conch,midnight,gigapath,hopt1 W5_ORDER=cheap DEADLINE=none ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh  # week 5 (scripts/plan_w5.py)
```

## 12. Known issues

- **ROI crops without `samp` are not uniform.** A recipe with `roicrop` sets `roi_crop_mix` to `{uniform: 1.0}`, but merging with the config defaults keeps `insitu: 0.25` and `normal: 0.25`. Crops are therefore centred 2/3 at random, 1/6 on In situ and 1/6 on Normal gland. Every comparison above used the same code, so it is left unchanged. Describe the sampling this way when writing up the method.
- **Selection on Validation.** Recipe options, ensemble members, class biases and the final model were all chosen on Validation, so Validation scores of the chosen models are optimistic. Test (Section 1.1) is the confirmation: `ens_w4` scores 0.565 there, against 0.625 on Validation.
- **Members picked on Validation.** Both `ens_w4` members are seed 43: UNI2-h's best seed (0.618; the other seeds score 0.582 and 0.575) and H-optimus-0's weakest (0.578; 0.603 and 0.596). Greedy selection picked the pair that combines best on Validation. Check B (Section 6.3) shows the pool stays ahead when selection is redone on other patients, but the published 0.625 still includes the luck of this choice.
- **H-optimus-0, Midnight-12k and Prov-GigaPath train at batch 8 × 2.** They see the same 16 images per optimizer step, but the decoder's BatchNorm sees 8 at a time. The other encoders use batch 16. UNI2-h `c1024` (Section 7.2) trains at batch 4 × 2 after its out-of-memory retry, against batch 8 in its config file.
- **Test was run four times.** On 2026-12-16 for `ens_w4` and the control (Section 1.1), on 2026-12-18 for `ens_w6` (Section 14.5), on 2026-12-19 for `ens_w6` with the In situ filter (Section 14.5), and on 2026-12-20 for `ens_w7` (Section 15.4). The team changed the rule of evaluation.md Section 5.5 on 2026-12-18: models are still chosen on Validation only, and Test measures the chosen final model. `ens_w6`, its filter and `ens_w7` were each fixed on Validation before their Test run, but whoever reads the Test numbers should know that four final candidates were measured on it.
- **Seams at patch borders.** `tta` predicts each 512 px patch on its own, without its neighbours. Stitched ROIs therefore show straight edges where a region crosses a patch border (Section 9.1). `slide` and `tta_slide` predict overlapping windows over the whole ROI and have no seams, but they scored lower than `tta` for every foundation-model run (Section 7.2). In `ens_w6` the In situ share is also decided per patch, so In situ areas, including its false positives, often end at patch borders (Section 14.5). Since 2026-12-19, the In situ filter of `ens_w6` removes most of these In situ areas (Section 14.6, A6).

## 13. Next steps (not run)

Choose on Validation only. Section 14.6 lists the ablations still missing.

- **H-optimus-1.** Its terms were accepted on 12/17, but Bioptimus reviews each request by hand, and access was still refused (HTTP 403) after the rerun. Once `python scripts/download_weights.py --fm-only --fm hopt1` works, move `outputs/ens_w5` and `outputs/decide_w5` aside first: the runner counts a command as done when its output file exists, so it would not rebuild them. Then the same `PLAN=w5` command (Section 11) adds its 3 runs and redoes the week-5 ensemble; finished runs are skipped. Judging by Midnight-12k (56 minutes per seed with prediction), that is about 3.5 GPU hours with the ensemble. H-optimus-1 has the architecture of H-optimus-0, one of the two best week-4 encoders.
- **Done in week 6: keep the In situ gain of 1024 px crops without losing Normal gland.** Mixing the `c1024` runs into `ens_w4` did not do it (Section 7.4); using them only for the In situ share inside the tumour did (Section 14.4).
- **Done 2026-12-19: In situ false positives in ROIs without In situ** (Section 14.6, A6). Overlapping windows lose real In situ (0.627). Dropping In situ components smaller than 2000 px or with a mean In situ share below 0.8 raises per-ROI mIoU from 0.665 to 0.710 on Validation. Added to `ens_w6` on 2026-12-19 (`insitu_filter` in `ensemble.json`); it goes into the combination with v3 as part of `ens_w6` (Section 14.7). Test, run once for it: 0.595, per-ROI mIoU 0.709 (Section 14.5).
- **Done 2026-12-19: K3, which v3 members matter** (Section 14.8). No subset of v3 helps the filtered `ens_w6`.
- **Done 2026-12-21: H, v3's hierarchical loss on our In situ models** (Section 15.5). Not adopted: as the In situ source of `ens_w7` it loses 0.023 to 0.031 (TCGA In situ 0.216 → under 0.09).
- **From `exp/segnext-fusion`** (Section 10.3): TTA at two scales (1.0 and 0.75) on the week-4 encoders. Its In situ vs Invasive loss term was adopted in week 6 (Section 14.3).

## 14. Week 6 (2026-12-17 to 2026-12-18): In situ, and the final model `ens_w6`

`ens_w4` labelled 53% of Validation In situ pixels as Invasive (Section 9), its largest error. Week 6 tried two fixes, a wider view at inference and a loss term for In situ vs Invasive, and then changed the final model. Every choice below was made on Validation. Scripts, logs and result files are in [`results/w6/`](../results/w6/).

### 14.1 Code

- `src/losses.py`: `subtype_loss`, a cross-entropy between Invasive and In situ on the pixels labelled one of the two, using those two logits only. `loss.subtype` sets its weight (default 0, off) and `loss.subtype_insitu_weight` the weight of In situ inside it (default 1). The defaults leave every earlier run unchanged.
- `src/infer.py`, `scripts/predict.py`: modes `sNN` and `tta_sNN` (for example `tta_s75`). Each patch is predicted from a 512 / scale px window of the ROI centred on it, shrunk to 512 px, and only its own part of the output is kept. Like `slide`, they need `ALLOW_ROI_CONTEXT=1`.
- `scripts/ensemble.py`: an optional `subtype` entry in `ensemble.json` (Section 14.4). Without it every ensemble is unchanged: `ens_w4` applied with the new code gives the same confusion matrix and byte-identical prediction files.
- Tests: `results/w6/test_cpu.py` checks the loss against a hand-written 2-class cross-entropy (gradients reach only the two logits; configs without the new keys still build). `results/w6/test_align.py` checks that the wider views line up with the patch (best shift 0 px for `s75`).

### 14.2 A wider view at inference (no retraining)

The two `ens_w4` members predicted every Validation patch again from a 683 px (`tta_s75`) and a 1024 px (`tta_s50`) window (`results/w6/ms_results.md`).

| Combination | mIoU | Δ vs `ens_w4` (95% CI) | In situ | Normal gland | TCGA In situ |
|---|--:|--:|--:|--:|--:|
| `ens_w4` | 0.6254 | | 0.227 | 0.764 | 0.010 |
| UNI2-h at `tta_s75`, alone | 0.6261 | +0.0007 (−0.0144 to +0.0187) | 0.247 | 0.750 | 0.005 |
| `ens_w4` + both members at `tta_s75` | 0.6263 | +0.0008 (−0.0056 to +0.0080) | 0.220 | 0.770 | 0.006 |
| `ens_w4`, In situ share from the `tta_s50` views | 0.6279 | +0.0024 (−0.0075 to +0.0200) | 0.237 | 0.764 | 0.001 |

With the weight chosen on half the patients and scored on the other half (20 halves), no variant gained on average (−0.0002 to −0.0015, ahead in at most 9 of 20). TCGA In situ stays near 0: a model that did not learn In situ there does not find it by seeing more tissue.

### 14.3 Training with the In situ vs Invasive loss

UNI2-h with the week-4 recipe plus `loss.subtype` 0.5 and In situ weighted ×2, seeds 42–44, against the same recipe without the loss and the same seeds (`results/w6/w6_results.md`). Stage 1 used 512 px patches (`w6_uni2h_e6_lr5e-05_subtype0.5w2_sd4X`, 25 minutes per seed). Stage 2 used 1024 px ROI crops as in Section 7.2 (`w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd4X`, batch 4 × 2, 58 minutes per seed). Predictions: `tta`, final.pt.

| Setting (3-seed mean, `tta`) | mIoU (sd) | Other | Invasive | In situ | Normal gland | In situ→Invasive | TCGA In situ |
|---|--:|--:|--:|--:|--:|--:|--:|
| UNI2-h 512 (week 4) | 0.5916 (0.0228) | 0.810 | 0.684 | 0.192 | 0.680 | 0.548 | 0.012 |
| UNI2-h 512 + loss | 0.5980 (0.0174) | 0.809 | 0.685 | 0.215 | 0.683 | 0.521 | 0.037 |
| UNI2-h 1024 (week 5, `c1024`) | 0.5973 (0.0046) | 0.818 | 0.678 | 0.290 | 0.604 | 0.391 | 0.130 |
| UNI2-h 1024 + loss | 0.5989 (0.0109) | 0.816 | 0.674 | 0.325 | 0.580 | 0.332 | 0.192 |

Differences of 3-seed means (patient bootstrap, 95% CI):

- 512 px: mIoU +0.0064 (−0.0016 to +0.0133), below the 0.0134 threshold. In situ IoU +0.023 (+0.006 to +0.046) and In situ→Invasive −0.027 (−0.052 to −0.008): both CIs exclude 0.
- 1024 px: mIoU +0.0016 (−0.0152 to +0.0208). In situ IoU +0.036 (−0.015 to +0.083), Normal gland −0.024 (−0.058 to +0.027), In situ→Invasive −0.058 (−0.111 to +0.000).

The loss moves In situ the right way, but as a single model it does not pass the mIoU threshold, and at 1024 px the Normal gland loss cancels the In situ gain. Averaging the new runs into `ens_w4` did not help either: the best combination gained +0.003 (CI includes 0), and the combination chosen on patient halves lost 0.022 on the other half (ahead in 1 of 20).

### 14.4 Subtype fusion and the choice of `ens_w6`

The new runs are used only for the decision they improve (`results/w6/fuse_results.md`). `ens_w4` still decides Other, Normal gland and the tumour amount p1 + p2. Inside the tumour, the In situ share becomes r = (1 − a) · p2 / (p1 + p2) + a · q2 / (q1 + q2), where q is the mean of the 3 seeds of a new model set (no seed is picked). Other and Normal gland cannot change.

| In situ share from (mean of 3 seeds) | a | mIoU | Δ vs `ens_w4` (95% CI) | In situ | Normal gland | In situ→Invasive | TCGA In situ |
|---|--:|--:|--:|--:|--:|--:|--:|
| none (`ens_w4`) | 0 | 0.6254 | | 0.227 | 0.764 | 0.533 | 0.010 |
| 1024 + loss | 0.5 | 0.6386 | +0.0132 (−0.0004 to +0.0343) | 0.277 | 0.765 | 0.470 | 0.056 |
| **1024 + loss** | **1** | **0.6549** | +0.0295 (−0.0182 to +0.0801) | **0.344** | 0.765 | **0.345** | **0.198** |
| 1024 without the loss (week 5) | 1 | 0.6429 | +0.0175 (−0.0220 to +0.0528) | 0.301 | 0.765 | 0.393 | 0.137 |
| 512 + loss | 1 | 0.6246 | −0.0008 (−0.0063 to +0.0021) | 0.224 | 0.765 | 0.538 | 0.012 |

- Both parts matter: without the loss the fusion gains less (0.6429), and the 512 px runs give nothing.
- The choice: 13 options (3 sources × a in 0.25, 0.5, 0.75, 1, plus `ens_w4`). Picked on half the patients and scored on the other half (20 halves), the pick beat `ens_w4` by +0.011 ± 0.016, ahead in 17 of 20. Every pick used "1024 + loss", 14 of them with a = 1. The best option on all of Validation, "1024 + loss" with a = 1, became `ens_w6`.
- [`results/ensembles/ens_w6/ensemble.json`](../results/ensembles/ens_w6/ensemble.json) holds it. `scripts/ensemble.py apply` reproduces the analysis exactly (the same confusion matrix on both splits).

### 14.5 `ens_w6` on Validation and Test

These are the numbers of the 12/18 version of `ens_w6`, before the In situ filter of 2026-12-19 (Section 14.6, A6). The filtered version, run on Test on 2026-12-19, follows below the figures. Test was run for `ens_w6` alone on 2026-12-18, after the choice above. The 5 members' `tta` Test probabilities are in `~/w6/test_outputs`; `ens_w4` rebuilt from them gives 0.5649, with the same confusion matrix as on 12/16. Full panel: `results/w6/eval_final_{validation,test}.md`.

| Metric | `ens_w6` Validation | `ens_w4` Validation | `ens_w6` Test | `ens_w4` Test |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.655** (0.556–0.727) | 0.625 (0.528–0.698) | **0.589** (0.474–0.688) | 0.565 (0.453–0.675) |
| IoU Other / Invasive / In situ / Normal gland | 0.816 / 0.694 / 0.344 / 0.765 | 0.816 / 0.693 / 0.227 / 0.764 | 0.831 / 0.699 / 0.366 / 0.462 | 0.831 / 0.697 / 0.271 / 0.462 |
| In situ IoU by source: TCGA / RUMC / JB | 0.198 / 0.602 / 0.686 | 0.010 / 0.598 / 0.468 | 0.417 / 0.163 / 0.193 | 0.336 / 0.000 / 0.000 |
| In situ→Invasive rate (lower is better) | 0.345 | 0.533 | 0.295 | 0.476 |
| In situ regions found / predicted In situ regions | 6 of 9 / 43 | 3 of 9 / 21 | 15 of 28 / 56 | 12 of 28 / 28 |
| In situ lesion F1 | 0.319 | 0.392 | 0.441 | 0.490 |
| Per-ROI / per-patient mIoU | 0.665 / 0.641 | 0.689 / 0.682 | 0.690 / 0.653 | 0.698 / 0.655 |
| Worst-10% ROI mIoU | 0.374 | 0.334 | 0.293 | 0.281 |
| Boundary F1 (16 px) | 0.559 | 0.546 | 0.496 | 0.516 |
| mIoU by source: TCGA / RUMC / JB | 0.562 / 0.732 / 0.794 | 0.515 / 0.731 / 0.736 | 0.503 / 0.605 / 0.576 | 0.482 / 0.565 / 0.532 |
| Δ mIoU vs `ens_w4` (paired patient bootstrap) | +0.030 (−0.018 to +0.080) | | +0.025 (−0.037 to +0.052) | |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.191 (+0.103 to +0.262)** | +0.161 (+0.069 to +0.228) | **+0.104 (+0.012 to +0.180)** | +0.079 (−0.012 to +0.166) |

- **Against the control on Test**, `ens_w6` is the first final model whose mIoU gain has a CI that excludes 0, P(Δ ≤ 0) = 0.014. In situ IoU +0.220 (+0.065 to +0.337), In situ→Invasive −0.287 (−0.372 to −0.050), per-ROI mIoU +0.058 (+0.013 to +0.099), per-patient mIoU +0.054 (+0.001 to +0.100), boundary F1 +0.130 (+0.045 to +0.200).
- **Against `ens_w4`**, the gain has a CI that includes 0 on both splits: In situ comes from few patients (9 regions in Validation, 11 Test patients).
- **The cost: In situ false positives.** Per-ROI and per-patient mIoU and In situ lesion F1 drop slightly. The whole drop comes from ROIs without In situ in the ground truth, where the new members call a few patches In situ: 6 of 39 such ROIs on Validation (roi_0114, 0168, 0221, 0245, 0260, 0285; each about −0.3 ROI mIoU, because In situ then enters the ROI's mean with IoU 0) and 2 of 38 on Test (roi_0244, 0272). The gains are on ROIs with In situ: roi_0194 (TCGA, In situ 0.001 → 0.527), roi_0216 (TCGA, 0.053 → 0.529) and roi_0153 (JB, 0.469 → 0.691) on Validation; roi_0236 (TCGA, 0.436 → 0.711) and roi_0075 (RUMC, 0.000 → 0.224) on Test. The In situ share is decided per 512 px patch, so these areas have square edges.
- Inference runs 5 models with 8-way TTA (the 2 members and the 3 In situ models).

![ens_w6 on a TCGA ROI where ens_w4 found no In situ](figures/roi_val_0194_insitu_w6.jpg)

![ens_w6 false positive: square In situ areas in an Invasive-only TCGA ROI](figures/roi_val_0260_insitu_fp_w6.jpg)

#### Test of the filtered version (2026-12-19)

The In situ filter (Section 14.6, A6) was added on Validation, and K1–K2 (Section 14.7) found no gain from adding the v3 ensemble, so `ens_w6` with the filter was the pick on Validation. Test was then run once for it (`scripts/ensemble.py apply --split test --final --root ~/w6/test_outputs`, script [`results/test/run_test_filter.sh`](../results/test/run_test_filter.sh)). On Test the filter dropped 66 of 93 In situ components (544,680 px). Full panels: `results/test/eval_filter_test_vs_{control,nofilter}.md`, and the same on Validation in `results/w6/eval_filter_val_vs_{control,nofilter}.md`. Stitched Test ROIs: `outputs/final/rois_test/` on the GPU machine, with the 12/18 version, `ens_w4` and control seed 42 side by side (43 of 43 ROIs pass the stitching check).

| Metric | `ens_w6` Validation | `ens_w6` Test | 12/18 version (no filter) Validation | 12/18 version Test |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.665** (0.562–0.740) | **0.595** (0.474–0.703) | 0.655 (0.556–0.727) | 0.589 (0.474–0.688) |
| IoU Other / Invasive / In situ / Normal gland | 0.816 / 0.703 / 0.376 / 0.765 | 0.830 / 0.706 / 0.384 / 0.460 | 0.816 / 0.694 / 0.344 / 0.765 | 0.831 / 0.699 / 0.366 / 0.462 |
| In situ IoU by source: TCGA / RUMC / JB | 0.215 / 0.603 / 0.721 | 0.438 / 0.173 / 0.000 | 0.198 / 0.602 / 0.686 | 0.417 / 0.163 / 0.193 |
| In situ→Invasive rate (lower is better) | 0.362 | 0.308 | 0.345 | 0.295 |
| In situ regions found / predicted In situ regions | 6 of 9 / 20 | 15 of 28 / 27 | 6 of 9 / 43 | 15 of 28 / 56 |
| In situ / Normal gland lesion F1 | 0.500 / 0.693 | 0.545 / 0.641 | 0.319 / 0.693 | 0.441 / 0.690 |
| Per-ROI / per-patient mIoU | 0.710 / 0.698 | 0.709 / 0.670 | 0.665 / 0.641 | 0.690 / 0.653 |
| Worst-10% ROI mIoU | 0.375 | 0.311 | 0.374 | 0.293 |
| Boundary F1 (16 px) | 0.574 | 0.509 | 0.559 | 0.496 |
| mIoU by source: TCGA / RUMC / JB | 0.568 / 0.732 / 0.804 | 0.510 / 0.607 / 0.531 | 0.562 / 0.732 / 0.794 | 0.503 / 0.605 / 0.576 |
| Δ mIoU vs the 12/18 version (paired patient bootstrap) | +0.010 (−0.007 to +0.046) | +0.005 (−0.003 to +0.027) | | |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.201 (+0.113 to +0.275)** | **+0.109 (+0.015 to +0.188)** | +0.191 (+0.103 to +0.262) | +0.104 (+0.012 to +0.180) |

- **Against the 12/18 version on Test**: mIoU +0.005 (−0.003 to +0.027), per-ROI mIoU +0.019 (+0.002 to +0.040), per-patient mIoU +0.018 (−0.001 to +0.042), In situ IoU +0.017 (−0.015 to +0.100), In situ→Invasive +0.013 (+0.000 to +0.041). The same direction as on Validation (+0.010; per-ROI +0.046), smaller.
- **Against the control on Test**: +0.109 (+0.015 to +0.188), P(Δ ≤ 0) = 0.015; In situ IoU +0.237 (+0.068 to +0.393), per-ROI mIoU +0.077 (+0.034 to +0.118), per-patient mIoU +0.071 (+0.021 to +0.115), boundary F1 +0.143 (+0.039 to +0.217).
- **What it costs on Test.** Every JB In situ area of the 12/18 version is removed (JB In situ 0.193 → 0.000), and Normal gland lesion F1 falls from 0.690 to 0.641. This is reported as measured; the filter is not re-tuned on Test.

### 14.6 Ablations of `ens_w6` (2026-12-19)

Each part of `ens_w6` was tested on Validation by changing one thing at a time; Test was not used. Scripts, run configs, the queue and full tables are in [`results/abl2/`](../results/abl2/): `abl2_analysis.py` writes `abl2_results.{md,json}`, `run_abl2.sh` ran the 21 trainings and the predictions, and `test_abl2.py` checks the new decoder option. A1–A4 and the B1-branch data checks on UNI2-h (Section 13) were run by other sessions; their scripts and results are copied into `results/abl2/prior/`.

| ID | Question | Answer |
|---|---|---|
| E1 | Is the encoder gain pathology pretraining, or only a big model? | Pathology pretraining: H-optimus-0 0.592 against the same ViT-g/14 with natural-image weights 0.538 (+0.054) |
| E2 | Does the decoder matter? | No: UPerNet 0.592, UPerNet without pyramid pooling 0.602, SegFormer-style MLP head 0.592 |
| E3 | Does Phikon-v2 + UPerNet with a near-baseline recipe beat the control with 3 seeds (it was 1 seed)? | Yes: 0.516 against the control's 0.464; every seed beats every control seed |
| A5 (E4) | What do the In situ models need? | The 1024 px view. The loss adds +0.012, but only together with it |
| A1 | Does each part of `ens_w6` help? | Yes. Without H-optimus-0: −0.014 (CI excludes 0); without the fusion: −0.030 |
| A2 | Seed luck? | The published seed pair is the best of 9; the mean of all 9 pairs is 0.641 (`ens_w6`) |
| A3 | Two encoders, or just two models? | Mostly two models: +0.002 over a same-encoder pair, +0.015 on Normal gland |
| A4 | Does TTA help? | +0.011 on `ens_w4`, nothing on `ens_w6` |
| SW | Was the loss weight a lucky pick? | No: (0.5, In situ ×2) is the best of 4 settings, and of the 12-run average |
| A6 | Can the square In situ false positives be fixed? | Yes, with a filter on low-share In situ components: per-ROI mIoU +0.046 (CI excludes 0). Added to `ens_w6` on 2026-12-19; on Test, run once afterwards, per-ROI +0.019 (Section 14.5) |

**What this means for the path from the baselines to `ens_w6`.** The step from B3 (0.464) to a pathology foundation model is the encoder: a large ViT plus the recipe gives about +0.07 even with natural-image weights (DINOv2 0.538, against B3 with its own recipe, so approximate), and pathology pretraining about +0.05 more (E1). UPerNet itself adds nothing (E2), so the move to Phikon-v2 + UPerNet (M7 + M4) should be credited to the encoder (M7), not to UPerNet (M4). The In situ step needs the 1024 px view, and the loss only helps on top of it (A5).

#### Ablations of the ensemble (CPU)

These come from saved Validation probabilities (CPU only), plus plain-mode predictions of the 5 models for A4. Every option uses a paired patient bootstrap with 2000 resamples. The script reproduces `ens_w6` (0.6549), `ens_w4` (0.6254) and each single model's saved metrics exactly.

**A1. Leave one part out**

| Removed | mIoU | Δ vs `ens_w6` (95% CI) | What changes |
|---|--:|--:|---|
| The In situ fusion (= `ens_w4`) | 0.625 | −0.030 (−0.080 to +0.018) | In situ 0.344 → 0.227; TCGA In situ 0.198 → 0.010 |
| H-optimus-0 | 0.641 | **−0.014 (−0.027 to −0.004)** | Normal gland 0.765 → 0.727 |
| UNI2-h | 0.628 | −0.027 (−0.113 to +0.014) | JB In situ and Normal gland drop |
| The 3-seed mean of the In situ models (one seed only) | 0.645–0.657 | −0.010 to +0.002 | The mean is the safe choice |
| The fusion rule (In situ models averaged in as members) | 0.616 | −0.039 (−0.094 to +0.012) | Normal gland 0.692 |
| Both base members (In situ models alone) | 0.608 | **−0.047 (−0.095 to −0.020)** | Normal gland 0.594 |

**A2. Seed luck.** Over all 9 (UNI2-h seed, H-optimus-0 seed) pairs:

| | Mean of 9 pairs | Published pair (43, 43) | Optimism | Every seed averaged (no choice) |
|---|--:|--:|--:|--:|
| `ens_w4` | 0.604 ± 0.014 | 0.625, rank 1 of 9 | +0.021 (CI excludes 0) | 0.606 |
| `ens_w6` | 0.641 ± 0.009 | 0.655, rank 1 of 9 | +0.014 (CI excludes 0) | 0.647 |

The fusion gain does not depend on the seed pair: it is positive for **9 of 9** pairs (+0.025 to +0.044, mean +0.037).

**A3. Two encoders or just two models** (plain averaging, no fusion). Any two-model average beats a single model by +0.010 to +0.012 (CIs exclude 0). A cross-encoder pair (UNI2-h + H-optimus-0) beats a same-encoder seed pair by only +0.002 (−0.001 to +0.005) in mIoU. It is clearly better on Normal gland, +0.015 (+0.003 to +0.031), and slightly worse on In situ (−0.009).

**A4. TTA.** Single models: plain vs TTA −0.005 to +0.002 (within noise). `ens_w4`: TTA adds +0.011 (+0.003 to +0.021), mostly In situ. `ens_w6`: all-plain 0.654 vs 0.655. Once the fusion decides In situ, TTA adds almost nothing.

**A5 (E4). The two parts of the In situ models.** The In situ share comes from the mean of 3 seeds, a = 1. The new cell is 512 px without the loss.

| In situ share from | No extra loss | In situ vs Invasive loss (0.5, In situ ×2) |
|---|--:|--:|
| 512 px patches | 0.622 | 0.625 |
| 1024 px ROI crops | 0.643 | **0.655** (= `ens_w6`) |
| None (`ens_w4`) | 0.625 | |

The 1024 px view does most of the work. The loss adds +0.012, but only together with the 1024 px view. At 512 px neither part helps: the share from 512 px runs without the loss is even slightly below `ens_w4` (−0.003).

**A6. The square In situ false positives.** There were two ideas. The first predicts the In situ models with overlapping 1024 px windows instead of one 512 px patch at a time. The second drops some In situ components of each stitched ROI and relabels their pixels to the best class other than In situ. A component is dropped if it is smaller than A px, or if its mean In situ share from the In situ models is below t. The grid has 48 options: 2 prediction modes × A in {0, 2k, 5k, 10k, 20k, 50k} × t in {0, 0.6, 0.7, 0.8}.

| Option | Pooled mIoU | Δ vs `ens_w6` (95% CI) | Per-ROI mIoU | Δ per-ROI (95% CI) | In situ lesion F1 | Real In situ regions found / In situ regions predicted |
|---|--:|--:|--:|--:|--:|--:|
| `ens_w6` | 0.655 | | 0.665 | | 0.319 | 6 of 9 / 43 |
| In situ models with overlapping windows | 0.627 | −0.028 (−0.068 to +0.010) | 0.682 | +0.017 (−0.016 to +0.057) | 0.295 | 2 of 9 / 25 |
| **Filter: A = 2000 px, t = 0.8** | **0.665** | +0.010 (−0.007 to +0.046) | **0.710** | **+0.046 (+0.018 to +0.080)** | **0.500** | 6 of 9 / 20 |
| Filter: A = 50000 px, t = 0.8 | 0.665 | +0.010 (−0.009 to +0.046) | 0.711 | +0.046 (+0.016 to +0.083) | 0.550 | 5 of 9 / 11 |

- **Split-half check** (chosen on half the patients, scored on the other half, 20 splits). On per-ROI mIoU the pick gains **+0.037 ± 0.014 and is ahead in 20 of 20**. On pooled mIoU it gains only +0.003 ± 0.008 (ahead in 14 of 20): the false positives are few pixels but cost whole ROIs.
- **Which ROIs change.** With A = 2000, t = 0.8, 7 ROIs without In situ go from about 0.58 to about 0.90 ROI mIoU: roi_0114, 0117, 0168, 0221, 0245, 0260 and 0285. Five of them are among the 6 false-positive ROIs listed in Section 14.5. The cost falls on roi_0216 (TCGA, real In situ): In situ IoU drops from 0.529 to 0.407.
- **Overlapping windows** remove the square edges but lose real In situ. This matches every earlier `tta` vs `slide` comparison on foundation models.
- **Added to `ens_w6` on 2026-12-19.** The loss-weight sweep (SW below) left the In situ source of `ens_w6` as it is, so the filter with A = 2000 px and t = 0.8 was added: the best pooled mIoU on Validation, and almost the best per-ROI mIoU (0.710 vs 0.711; A = 50000 loses one of the 9 real In situ regions). It is the optional `insitu_filter` entry of `scripts/ensemble.py` (`results/ensembles/ens_w6/ensemble.json`; the version without it is kept as `ens_w6_nofilter`, and in `outputs/final_ens_w6_nofilter` on the GPU machine). `results/abl2/check_filter.py` checks it: without the filter `ensemble.py apply` gives the old confusion matrix and byte-identical PNGs; with it, exactly the IoUs above, computed separately by `abl2_analysis.py`. Stitched Validation ROIs give pooled mIoU 0.6652 and per-ROI mIoU 0.7104. After K1–K2 left the filtered `ens_w6` as the Validation pick (Section 14.7), Test was run once for it on 2026-12-19 (Section 14.5): 0.595 against 0.589 for the 12/18 version (+0.005, −0.003 to +0.027), per-ROI mIoU 0.690 → 0.709 (+0.019, +0.002 to +0.040).

![ens_w6 with the In situ filter on roi_0260: the square In situ areas of the 12/18 version are gone (ROI mIoU 0.576 → 0.923)](figures/roi_val_0260_insitu_filter_w6.jpg)

#### Encoder and decoder (E1, E2; GPU)

All runs use the week-4 recipe (6 epochs, encoder LR 5e-5, EMA, batch 8 × 2), `tta`, final.pt, 3 seeds. Differences are between 3-seed means, with a patient bootstrap; the threshold for "better" is 0.0134.

**E1. Pathology pretraining or just a big model?** H-optimus-0 against DINOv2 ViT-g/14 reg4 trained on natural images (LVD-142M). They have the same timm architecture (1.1B parameters), the same layers 9/19/29/39, UPerNet and recipe.

| Encoder | mIoU (sd) | Invasive | In situ | Normal gland | RUMC In situ |
|---|--:|--:|--:|--:|--:|
| H-optimus-0 (pathology) | **0.592** (0.013) | 0.693 | 0.176 | 0.684 | 0.556 |
| DINOv2 ViT-g/14 (natural images) | 0.538 (0.009) | 0.661 | 0.101 | 0.581 | 0.274 |

Pathology pretraining adds **+0.054 (−0.021 to +0.113)**, four times the threshold. Every H-optimus-0 seed (0.578–0.603) beats every DINOv2 seed (0.527–0.544). The CI includes 0 because Normal gland varies a lot between patients: +0.103 (−0.15 to +0.26). In situ gains +0.075. A rough split of the step from B3 (0.464) to H-optimus-0 (0.592): about +0.07 from a large ViT encoder plus the recipe, and about +0.05 from pathology pretraining. B3 uses its own recipe, so the first part is only approximate.

**E2. Does the decoder matter?** UNI2-h with only `model.decoder` changed (`upernet`, `upernet_noppm`, `mlp`; new option in `src/pfm.py`, default unchanged).

| Decoder | mIoU (sd) | In situ | Normal gland | In situ→Invasive |
|---|--:|--:|--:|--:|
| UPerNet (PPM + FPN, as in `ens_w6`) | 0.592 (0.023) | 0.192 | 0.680 | 0.548 |
| UPerNet without pyramid pooling | 0.602 (0.006) | 0.212 | 0.701 | 0.512 |
| SegFormer-style MLP head | 0.592 (0.013) | 0.183 | 0.694 | 0.530 |

- **Pyramid pooling** (the PSP / DeepLabV3+ idea), UPerNet − no PPM: −0.010 (−0.024 to +0.003). It does not help. Without it, fewer In situ pixels are labelled Invasive (−0.036, CI excludes 0), and seeds vary less.
- **FPN top-down path** (the U-Net skip idea), no PPM − MLP: +0.010 (−0.003 to +0.025), below the threshold.
- **UPerNet vs SegFormer's MLP head**: −0.0002. They are the same.

With a strong pathology encoder, the decoder does not matter. The report should credit the encoder, not UPerNet.

#### Loss weights and Phikon-v2 seeds (SW, E3; GPU)

**SW. Was the loss weight a lucky pick?** UNI2-h on 1024 px crops with the In situ vs Invasive loss, 3 seeds per setting, `tta`, final.pt. The last column uses each setting's 3 seeds as the In situ source of the fusion, with the best a in {0.25, 0.5, 0.75, 1}.

| Loss weight, In situ weight inside it | Single model mIoU (sd) | In situ | Normal gland | In situ→Invasive | As In situ source of the fusion |
|---|--:|--:|--:|--:|--:|
| **0.5, ×2 (`ens_w6`)** | 0.599 (0.011) | **0.325** | 0.580 | **0.332** | **0.655** (a = 1) |
| 0.25, ×2 | 0.600 (0.007) | 0.316 | 0.590 | 0.366 | 0.654 (a = 0.75) |
| 1, ×2 | 0.600 (0.008) | 0.301 | 0.605 | 0.391 | 0.654 (a = 1) |
| 0.5, ×1 | 0.599 (0.002) | 0.288 | 0.611 | 0.406 | 0.646 (a = 1) |
| All 12 runs averaged | | | | | 0.655 (a = 0.75) |

- As single models, all four settings tie in mIoU. They differ on In situ: the `ens_w6` setting labels the fewest In situ pixels as Invasive. Without the extra In situ weight (×1), that rate rises by +0.074 (+0.010 to +0.136).
- In the fusion, no setting beats the `ens_w6` setting, and neither does the average of all 12 runs. The split-half check (21 options, including `ens_w4`) picks the `ens_w6` setting in 13 of 20 halves. So (0.5, ×2) was not a lucky pick, and the In situ source of `ens_w6` stays.
- With the A6 filter added, the 12-run average is no better either (per-ROI mIoU 0.703 vs 0.710).

**E3. Phikon-v2 + UPerNet against the control, 3 seeds.** Phikon-v2 + UPerNet with the near-baseline recipe (`t1_pfm_r0`: 10 epochs, LR 2e-5, batch 8, no EMA, 200 warm-up steps), against the control (SegFormer MiT-B2, B3 recipe, `t1_sf2_r0`). Both use the best Validation epoch, plain, scored from the per-patch confusion matrices saved in training.

| Model | Seeds 42 / 43 / 44 | Mean (sd) | Invasive | In situ | Normal gland |
|---|---|--:|--:|--:|--:|
| Phikon-v2 + UPerNet | 0.522 / 0.514 / 0.513 | **0.516** (0.005) | 0.667 | 0.086 | 0.511 |
| SegFormer MiT-B2 (control) | 0.471 / 0.466 / 0.456 | 0.464 (0.008) | 0.643 | 0.102 | 0.318 |

- **+0.052 (−0.051 to +0.142).** Every Phikon-v2 seed beats every control seed. Almost all of the gain is Normal gland: +0.193 (−0.22 to +0.52; the CI is wide because Normal gland varies a lot between patients). Invasive gains +0.023 (+0.006 to +0.040). In situ does not improve (−0.017).
- Reproducibility: seed 42, retrained with today's code, gives 0.5245 (original 0.5219).
- The earlier evidence was one seed (0.498, stable mIoU).
- `t1_sf2_long` (SegFormer with the tuned recipe), seeds 43–44: not run.

### 14.7 Combining `ens_w6` with the `exp/segnext-fusion` v3 ensemble (K1–K2, 2026-12-19)

Kevin shared the per-patch probabilities of `N_final_v3_ensemble` (the equal average of 7 members) for Validation and Test (GitHub Release `v3-ensemble-probs`, issue #2; SHA-256 checked). Put into our patch order, they reproduce v3's 0.6284 on Validation and 0.5955 on Test exactly. Every choice below was made on Validation. No option uses the source of a patch. Test was used only to check the alignment: `ens_w6` (12/18) and v3, each alone, gave their known Test scores. Scripts and results are in [`results/k1k2/`](../results/k1k2/): `k_combo.py` scores the combinations with the 12/18 `ens_w6` (no filter), and `k_combo2.py` with the filtered `ens_w6`.

Probabilities are mixed as (1 − w) · `ens_w6` + w · v3 and rounded to 1/255, as in `scripts/ensemble.py`. K1 asks how to combine: w = 0.5 (nothing fitted), one weight w (grid 0 to 1 in steps of 0.05), or one weight per class. A fitted option counts only if it also wins when its weights are chosen on half the patients and scored on the other half (20 halves of 14 and 15 patients). K2 leaves one part out inside the combination. With the filter, each In situ component needs an In situ share. Two readings were tried: the combination's own share inside the tumour, p2 / (p1 + p2), which for `ens_w6` alone is exactly its fused share, and the share of our three In situ models.

| Option (Validation) | mIoU | In situ | Normal gland | Per-ROI mIoU | JB In situ | Δ mIoU vs `ens_w6` (95% CI) |
|---|--:|--:|--:|--:|--:|--:|
| `ens_w6` (filtered) | **0.6652** | 0.376 | 0.765 | 0.710 | 0.721 | |
| v3 | 0.6284 | 0.368 | 0.629 | 0.669 | 0.146 | −0.037 (−0.137 to +0.049) |
| w = 0.5, filter on the combination's share | 0.6266 | 0.239 | 0.750 | 0.701 | 0.000 | −0.039 (−0.104 to +0.009) |
| w = 0.5, filter on our In situ models' share | 0.6632 | 0.373 | 0.754 | 0.703 | 0.710 | −0.002 (−0.023 to +0.015) |
| w = 0.2 (best single weight on all of Validation), filter on the combination's share | 0.6673 | 0.378 | 0.768 | 0.714 | 0.712 | +0.002 (−0.003 to +0.009) |
| One weight per class (0.5, 0.8, 0.4, 0), filter on the combination's share | 0.6320 | 0.242 | 0.769 | 0.707 | 0.000 | −0.033 (−0.098 to +0.012) |

| Split-half check (fit on 14 patients, score on the other 15) | With the filter (on the combination's share) | Without the filter |
|---|--:|--:|
| One weight − `ens_w6` | −0.005 ± 0.022 (ahead 10/20) | −0.003 ± 0.026 (11/20) |
| One weight per class − `ens_w6` | −0.038 ± 0.038 (2/20) | −0.005 ± 0.024 (11/20, 1/16 of the pixels) |
| Picking among `ens_w6`, v3, w = 0.5 and the fitted weight − `ens_w6` | −0.019 ± 0.042 (9/20) | −0.003 ± 0.026 (11/20) |
| w = 0.5 − `ens_w6` (nothing fitted) | −0.026 ± 0.020 (2/20) | +0.007 ± 0.010 (16/20) |

- **With the filter, v3 adds nothing on Validation.** The best single weight (w = 0.2) gains +0.002, and chosen on half the patients it loses 0.005 on the other half. By the K1 rule, the pick is the filtered `ens_w6` alone; that is what Test measured (Section 14.5).
- **Without the filter**, the plain average was ahead: 0.6599 against 0.6549 (+0.005, −0.013 to +0.023), with In situ +0.019 and Normal gland −0.010. The best single weight, w = 0.4, reached 0.6618, and one weight per class 0.6673 (+0.012, +0.002 to +0.026), but both lost on held-out patients (table above). The filter alone gains +0.010. Both act on In situ, and their gains do not add up.
- **The filter's threshold does not carry over to a combination.** With the combination's own share, every w ≥ 0.3 removes JB's real In situ (0.72 → 0.00; pooled In situ 0.24). Averaging with v3, whose JB In situ is 0.146, pulls the share of large JB In situ areas below 0.8. With our In situ models' share, those areas stay.
- **K2: our In situ fusion is still needed inside the combination.** At w = 0.2 with the filter: without the fusion (`ens_w4` + v3, no filter) −0.047 (−0.102 to −0.001), In situ −0.175; In situ share from v3 instead of our In situ models −0.050 (−0.123 to +0.003), JB In situ 0.000; share from our In situ models only −0.001; filter on our In situ models' share −0.001. Without the filter at w = 0.5, dropping the fusion costs −0.040 (−0.093 to +0.005) and In situ −0.154.
- **K3**, which v3 members matter, ran once each member's probabilities arrived: no subset of v3 helps either (Section 14.8). **K4** ran on Kevin's side (issue #4, Validation, one seed each): for v3, scales 1.0 + 0.75 against 1.0 only +0.006 (−0.016 to +0.034), In situ +0.043; for its Kaiko ViT-B/8 member, the hierarchical loss +0.015 (−0.020 to +0.047), In situ +0.047; keeping only the In situ vs Invasive term of that loss costs Normal gland −0.115.
- **Caveat.** The filter was chosen on Validation for `ens_w6`, not for the combinations, so this comparison slightly favours `ens_w6`. Re-tuning the filter for each combination would add another choice made on the same 29 patients, so it was not done.

### 14.8 K3 and the final comparison with v3 (2026-12-19)

Kevin then shared the per-patch probabilities of each of the 7 v3 members (GitHub Release `v3-member-probs`, issue #2). Their SHA-256 and each member's mIoU match his manifest, and their equal average reproduces v3's file (0.628398; rounding moves 9 pixels of the confusion matrix). Files: [`results/k3/`](../results/k3/).

**K3: which v3 members matter.** 52 options on Validation: each member alone, v3 without one member, the 3 members trained with the hierarchical loss, the other 4, and each of these inside the combination with the filtered `ens_w6` at w = 0.2, 0.3 and 0.5 (filter on our In situ models' share, as in K2).

| Option (Validation) | mIoU | In situ | Normal gland | Per-ROI mIoU | Δ mIoU vs `ens_w6` (95% CI) |
|---|--:|--:|--:|--:|--:|
| `ens_w6` (filtered) | **0.6652** | 0.376 | 0.765 | 0.710 | |
| v3 (all 7) alone | 0.6284 | 0.368 | 0.629 | 0.669 | −0.037 (−0.137 to +0.049) |
| Best member alone (N1, Phikon-v2 with adapter) | 0.5857 | 0.239 | 0.597 | 0.656 | −0.079 (−0.155 to −0.017) |
| All 7, w = 0.2 | 0.6667 | 0.377 | 0.768 | 0.707 | +0.002 (−0.005 to +0.008) |
| The 3 members with the hierarchical loss, w = 0.2 | 0.6647 | 0.371 | 0.766 | 0.707 | −0.000 (−0.014 to +0.007) |
| The other 4, w = 0.2 | 0.6669 | 0.377 | 0.769 | 0.707 | +0.002 (−0.003 to +0.009) |
| Best of the 52 on all of Validation (v3 without N1, w = 0.3) | 0.6680 | 0.380 | 0.768 | 0.702 | +0.003 (−0.006 to +0.013) |

- **No subset of v3 helps.** Chosen on 14 patients and scored on the other 15 (20 halves), picking among all 52 options loses 0.005 ± 0.012 against `ens_w6` (ahead 6/20); picking only the weight of all 7 loses 0.002 ± 0.008 (5/20). K1–K3 therefore all leave the filtered `ens_w6` alone as the Validation pick.
- Inside v3 itself every member pulls its weight: dropping one costs 0.005 to 0.020 (N1 most: −0.020, −0.043 to −0.001).

**Final comparison of the two tracks** ([`results/final_cmp/`](../results/final_cmp/), CPU only, nothing chosen). Both models had already been measured on Test once. v3's predictions are the argmax of Kevin's probabilities, written as our PNG files; the valid pixels match exactly on both splits. Per source: [`results/compare_v3/diag_v3.md`](../results/compare_v3/diag_v3.md).

| Metric | `ens_w6` Validation | v3 Validation | Δ Validation (95% CI) | `ens_w6` Test | v3 Test | Δ Test (95% CI) |
|---|--:|--:|--:|--:|--:|--:|
| **mIoU** | **0.665** | 0.628 | +0.037 (−0.049 to +0.137) | **0.595** | **0.596** | −0.001 (−0.052 to +0.062) |
| IoU In situ / Normal gland | 0.376 / 0.765 | 0.368 / 0.629 | | 0.384 / 0.460 | 0.339 / 0.466 | |
| In situ→Invasive (lower is better) | 0.362 | 0.267 | | 0.308 | 0.428 | −0.120 (−0.223 to +0.005) |
| Per-ROI mIoU | 0.710 | 0.669 | +0.041 (+0.006 to +0.091) | 0.709 | 0.680 | +0.029 (−0.003 to +0.064) |
| Per-patient mIoU | 0.698 | 0.639 | +0.059 (+0.011 to +0.113) | 0.670 | 0.652 | +0.019 (−0.016 to +0.056) |
| Δ mIoU vs control (B3, 3 seeds) | +0.201 (+0.113 to +0.275) | +0.164 (+0.035 to +0.261) | | +0.109 (+0.015 to +0.188) | +0.110 (+0.030 to +0.180) | |
| Models / parameters | 5 / 3.91B | 7 / 2.19B | | | | |

- The two tracks tie on Test pooled mIoU and gain the same over the control. `ens_w6` is ahead per ROI and per patient and has fewer In situ false alarms. v3 is ahead on TCGA In situ (Validation 0.385 vs 0.215), and on Test on TCGA Normal gland.
- **Follow-up F: our In situ filter on v3** (`filter_v3.py` chooses on Validation, `filter_v3_test.py` measures the pick once on Test). `ens_w6`'s thresholds (A = 2000 px, t = 0.8) do not carry over: on Validation they remove real In situ (−0.050). Re-chosen on Validation (A = 10000 px, t = 0.6): Validation +0.009 (−0.001 to +0.030), per-ROI +0.025 (+0.006 to +0.055); Test −0.007 (−0.031 to +0.028), per-ROI +0.022 (+0.002 to +0.046). As for `ens_w6`, the filter fixes whole-ROI In situ false alarms; it does not raise pooled mIoU.
- **Follow-up H, prepared here, run on 2026-12-20 to 2026-12-21 (result in Section 15.5).** `hier_loss` in `src/losses.py` ports v3's three-level hierarchical loss (`_hierarchical_pathology_loss`; identical values on random inputs, both modes; off unless `loss.hier` is set). Configs in [`results/final_cmp/hier/`](../results/final_cmp/hier/): the week-6 1024 px recipe with `loss.hier` 0.25 instead of the subtype loss; H1 all three terms, H2 the In situ vs Invasive term only; 3 seeds each, about 1 GPU hour per seed. The question is whether it keeps the In situ gain of the subtype loss without its Normal gland loss.

## 15. Week 7 (2026-12-18 to 2026-12-21): overlapping windows, wider stain augmentation, the final model `ens_w7`, and v3's hierarchical loss

Everything here was chosen on Validation. 15.1 and 15.2 are inference only; 15.3 trains 4 new runs, 15.5 trains 6.

### 15.1 Overlapping 512 px windows on the `ens_w4` members (2026-12-18)

[`results/slide_check/`](../results/slide_check/) (`slide_check.py`, `report.txt`). `tta` predicts each 512 px patch on its own. `exp/segnext-fusion` predicts overlapping windows over the whole ROI instead. Modes, all with D4 TTA: `slide512` (512 px windows, stride 256, Gaussian weights), `slide512ms` (the same, averaged with a pass on the ROI scaled to 0.75), `slide1024` (our earlier 1024 px windows, as a check).

| Validation | `tta` | `slide512` | `slide512ms` | Δ `slide512ms` − `tta` (95% CI) |
|---|--:|--:|--:|--:|
| UNI2-h seed 43 | 0.6177 | 0.6217 | 0.6286 | +0.011 (−0.002 to +0.024); Normal gland +0.037 (+0.002 to +0.071) |
| H-optimus-0 seed 43 | 0.5781 | 0.5824 | 0.5834 | +0.005 (−0.009 to +0.026) |
| `ens_w4` (the two above) | 0.6254 | 0.6054 | 0.6200 | −0.006 (−0.029 to +0.014); In situ −0.045 |

- Both single models gain a little with `slide512ms`; 1024 px windows lose badly (UNI2-h 0.503).
- In `ens_w4`, which has no In situ fusion, the windows lose JB's In situ (0.468 → 0.127), so the ensemble does not gain. In `ens_w6` In situ comes from other models, so the windows were tested again there (15.2).

### 15.2 Overlapping windows inside `ens_w6` (S1, 2026-12-19)

[`results/slide_ens/`](../results/slide_ens/) (`slide_ens.py`, `score.md`). Each of the 5 models of `ens_w6` predicted Validation with `slide512` and `slide512ms`. 12 combinations of modes (base members × In situ models) were scored with the same fusion and filter, and again without the filter.

| Option (Validation, with the filter) | mIoU | In situ | Normal gland | Per-ROI mIoU | Δ mIoU vs `ens_w6` (95% CI) |
|---|--:|--:|--:|--:|--:|
| `ens_w6` (all `tta`) | 0.6652 | 0.376 | 0.765 | 0.710 | |
| **Base members `slide512ms`, In situ models `tta`** | **0.6722** | 0.377 | 0.785 | 0.713 | **+0.007 (+0.001 to +0.020)** |
| UNI2-h `slide512ms`, H-optimus-0 `tta`, In situ models `tta` | 0.6692 | 0.376 | 0.773 | 0.707 | +0.004 (−0.000 to +0.012) |
| Base members `slide512`, In situ models `tta` | 0.6593 | 0.372 | 0.739 | 0.700 | −0.006 (−0.043 to +0.017) |
| Base members `tta`, In situ models `slide512ms` | 0.6360 | 0.266 | 0.765 | 0.703 | −0.029 (−0.073 to −0.004) |
| All 5 `slide512ms` | 0.6426 | 0.266 | 0.785 | 0.706 | −0.023 (−0.068 to +0.007) |

- **It passes the split-half check.** Choosing among the 12 filtered options on 14 patients and scoring on the other 15 (20 halves) gains +0.004 ± 0.011 over `ens_w6`, ahead in 15 of 20 halves, and the bold option is picked in 16 of 20. It is the first candidate since `ens_w6` to pass this check.
- **The In situ models must stay on `tta`.** With windows on them, TCGA In situ falls from 0.215 to about 0.06, and every such option loses 0.023 to 0.040.
- The gain is at the Other / Invasive boundary and in Normal gland (0.765 → 0.785; TCGA Normal gland 0.573 → 0.601). JB's mIoU falls slightly (0.804 → 0.797).

### 15.3 Wider stain augmentation (S2, 2026-12-19 to 2026-12-20)

[`results/stain_w7/`](../results/stain_w7/) (`make_configs.py`, `score_stain.py`, `score.md`). v3 jitters stain more widely than our `hed` recipe. Our HED jitter at v3's width (scale U(0.65, 1.35), shift U(−0.05, 0.05), plus our colour jitter) was trained on the two base members' recipes: UNI2-h seeds 42–44 and H-optimus-0 seed 43, everything else unchanged.

| Comparison (Validation, `tta`) | Δ mIoU (95% CI) | Δ In situ | Δ Normal gland |
|---|--:|--:|--:|
| UNI2-h wide − base (3 seeds) | +0.005 (−0.007 to +0.020) | +0.007 | +0.011 |
| UNI2-h wide − our `hed` (3 seeds) | −0.012 (−0.024 to −0.002) | −0.021 | −0.023 |
| H-optimus-0 wide − base (seed 43) | +0.021 (−0.013 to +0.077) | +0.043 | +0.043 |

- Swapped into the filtered `ens_w6`, every version loses 0.003 to 0.008 (6 options). Choosing among them on half the patients is ahead of `ens_w6` in 0 of 20 halves (−0.004 ± 0.005). **Not adopted.**

### 15.4 The final model `ens_w7` (2026-12-20) and its Test run

`ens_w7` is the filtered `ens_w6` with one change at inference: its two base members (UNI2-h seed 43 and H-optimus-0 seed 43) predict with `slide512ms` instead of `tta`, the bold row of Section 15.2. The members, their weights, the In situ fusion (the three 1024 px UNI2-h runs, still on `tta`) and the filter (A = 2000 px, t = 0.8) are those of `ens_w6`. The spec is [`results/final_w7/ensemble.json`](../results/final_w7/ensemble.json), applied by `scripts/ensemble.py apply`; from the saved probabilities it reproduces 0.672228. `run_final_w7.sh` first re-predicted two Validation ROIs (identical to the saved probabilities), then predicted the two base members on Test once (28 minutes on the RTX 5090), applied the spec, scored and stitched. `outputs/final` on the GPU machine still holds `ens_w6`.

| Metric | `ens_w7` Validation | `ens_w7` Test | `ens_w6` Validation | `ens_w6` Test |
|---|--:|--:|--:|--:|
| **mIoU** (95% patient-bootstrap CI) | **0.672** (0.57–0.75) | **0.601** (0.48–0.71) | 0.665 (0.56–0.74) | 0.595 (0.47–0.70) |
| IoU Other / Invasive / In situ / Normal gland | 0.820 / 0.706 / 0.377 / 0.785 | 0.832 / 0.710 / 0.381 / 0.481 | 0.816 / 0.703 / 0.376 / 0.765 | 0.830 / 0.706 / 0.384 / 0.460 |
| In situ→Invasive rate (lower is better) | 0.361 | 0.297 | 0.362 | 0.308 |
| In situ regions found / predicted | 6 of 9 / 16 | 15 of 28 / 30 | 6 of 9 / 20 | 15 of 28 / 27 |
| Lesion F1 In situ / Normal gland | 0.571 / 0.699 | 0.551 / 0.688 | 0.500 / 0.693 | 0.545 / 0.641 |
| Per-ROI / per-patient mIoU | 0.713 / 0.703 | 0.710 / 0.672 | 0.710 / 0.698 | 0.709 / 0.670 |
| Worst-10% ROI mIoU | 0.378 | 0.290 | 0.375 | 0.311 |
| Boundary F1 (16 px) | 0.584 | 0.514 | 0.574 | 0.509 |
| mIoU by source: TCGA / RUMC / JB | 0.578 / 0.745 / 0.797 | 0.507 / 0.616 / 0.554 | 0.568 / 0.732 / 0.804 | 0.510 / 0.607 / 0.531 |
| Δ mIoU vs `ens_w6` (paired patient bootstrap) | +0.007 (+0.001 to +0.020) | +0.006 (−0.004 to +0.023) | | |
| **Δ mIoU vs the control** (paired patient bootstrap) | **+0.208 (+0.120 to +0.282)** | **+0.115 (+0.013 to +0.206)** | +0.201 (+0.113 to +0.275) | +0.109 (+0.015 to +0.188) |

- **On Test the gain over `ens_w6` has the same size as on Validation** (+0.006 against +0.007), but its CI includes 0 (P(Δ ≤ 0) = 0.18). As on Validation it comes from Normal gland (+0.021) and the Other / Invasive boundary; In situ does not move (−0.002).
- By source on Test: JB 0.531 → 0.554 (Normal gland 0.670 → 0.750), RUMC 0.607 → 0.616, TCGA 0.510 → 0.507. TCGA Normal gland is still the main failure (IoU 0.079 → 0.061; Section 14.5). The worst 10% of Test ROIs score slightly lower (0.311 → 0.290, −0.021, −0.061 to +0.006).
- Against the v3 ensemble of `exp/segnext-fusion` on Test: 0.601 against 0.596 (no paired CI computed; the two tied within ±0.06 for `ens_w6`, Section 14.8).
- Test has now been measured four times (Section 12). `ens_w7` was fixed on Validation before its Test run, like the three before it.

**From the weights with the repository's commands (2026-12-20, after the Test run).** The probabilities above were made by `results/slide_check/slide_check.py` and `results/final_w7/predict_test.py`. Their window code (`slide_canvas`, `predict_member`) is now the `slide512` and `slide512ms` modes of `src/infer.py` (`predict_slide_ms`), so `scripts/predict.py --mode slide512ms` makes them, and `scripts/ensemble.py apply` builds `ens_w7` from the five `final.pt` files alone. The README section "Reproduce the final model" lists the commands. Checked on 2026-12-20 on a clean copy of the repository on the GPU machine (data and weights linked, no saved probabilities): a 2-ROI smoke test gave probabilities identical to the saved ones (max |Δ| 0), and `ensemble.py apply` on Validation gave mIoU 0.6722281649895201, the same confusion matrix and In situ filter result, and 764 of 764 PNGs byte-identical, in 33 minutes for the 5 members on the RTX 5090 ([`results/final_w7/repro/`](../results/final_w7/repro/)). Test was not run again.

Files in the repository: the per-patch prediction PNGs of `ens_w7` for Validation (764) and Test (766) in `results/final_w7/out/pred_{validation,test}/`; whole-ROI predictions in `results/final_w7/out/rois_{validation,test}/pred/ens_w7/`; weight checksums in `results/final_w7/weights_sha256.txt`; the figures in `docs/figures/ens_w7/`, made by `results/final_w7/figures/`.

### 15.5 v3's hierarchical loss on our In situ models (follow-up H, 2026-12-20 to 2026-12-21)

[`results/final_cmp/hier/`](../results/final_cmp/hier/) (`configs/`, `run_hier.sh`, `score_hier.py`, `score.md`, `run.log`). Validation only; Test was not run. K4 (Section 14.7) suggested that v3's three-level hierarchical loss helps In situ (+0.047 on its Kaiko member), while its In situ vs Invasive term alone costs Normal gland, as our subtype loss does. So the three In situ models of `ens_w7` (UNI2-h, 1024 px ROI crops, `loss.subtype` 0.5 with In situ ×2; C below) were retrained with `loss.hier` 0.25 in place of the subtype loss, everything else unchanged: H1 with all three terms (v3's N10 setting), H2 with the In situ vs Invasive term only. 3 seeds each (42–44), `final.pt`, `tta`; 6 runs, 6 GPU hours on the RTX 5090. `score_hier.py` first rebuilds `ens_w7` from the saved probabilities (0.672228; 0.661913 without the filter).

| In situ models alone (`tta`, mean of 3 seeds) | mIoU | In situ | Normal gland | TCGA In situ | Δ mIoU vs C (95% CI) |
|---|--:|--:|--:|--:|--:|
| C: subtype loss (the In situ models of `ens_w7`) | 0.599 | 0.325 | 0.580 | 0.192 | |
| H1: hierarchical loss, all three terms | 0.598 | 0.275 | 0.624 | 0.108 | −0.001 (−0.023 to +0.019) |
| H2: hierarchical loss, In situ vs Invasive term only | 0.594 | 0.289 | 0.598 | 0.141 | −0.005 (−0.017 to +0.007) |

| In situ share of `ens_w7` from (with the filter) | mIoU | Δ mIoU vs `ens_w7` (95% CI) | In situ | TCGA In situ | Per-ROI mIoU |
|---|--:|--:|--:|--:|--:|
| C (= `ens_w7`) | **0.672** | | 0.377 | 0.216 | 0.713 |
| H1 | 0.642 | −0.031 (−0.080 to −0.002) | 0.267 | 0.067 | 0.700 |
| H2 | 0.649 | −0.023 (−0.067 to −0.000) | 0.289 | 0.084 | 0.707 |
| C + H1 (6 models) | 0.650 | −0.022 (−0.067 to −0.000) | 0.294 | 0.083 | 0.708 |
| C + H2 (6 models) | 0.669 | −0.004 (−0.011 to −0.000) | 0.364 | 0.197 | 0.712 |

- **Not adopted; `ens_w7` stays.** Every option loses to `ens_w7`, with every CI below 0. Choosing among the 5 options on 14 patients picks C in 20 of 20 halves. Without the filter the order is the same (C 0.662; H1 0.645, H2 0.651, C + H1 0.658, C + H2 0.658), so the filter thresholds, which were set on C's share, do not explain it.
- **The extra terms keep Normal gland but cost In situ.** As single models, H1 has Normal gland +0.044 and In situ −0.050 against C; H2 lies between them. This is the trade-off of K4 in reverse. Inside `ens_w7` the In situ models decide only the In situ share inside the tumour, so their Normal gland does not count there (Normal gland is 0.785 in every row) and only their In situ loss shows.
- **The loss is TCGA's In situ** (0.216 → 0.067 with H1, 0.084 with H2). RUMC and JB In situ move by at most 0.02.
- **As plain members** (the mean of the two base members and the group, no fusion, no filter; A1's "In situ models as plain members"), H1 is better than C: 0.627 against 0.617, Normal gland 0.752 against 0.712. It is still 0.046 below `ens_w7` (−0.095 to −0.006), so the In situ fusion stays the better way to use the 1024 px models.
