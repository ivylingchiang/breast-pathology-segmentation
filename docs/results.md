# Results (weeks 1–4, Validation and Test)

This page collects the experiment results up to 2026-12-12, the choice of the final model, the Test result, and a comparison with the other branches of the repository (Section 9). Every number is on the Validation split (29 patients) unless it is marked Test. Test was run once, on 2026-12-16, for the two entries fixed before any Test run: the final model and the control ([evaluation.md](evaluation.md), Section 5.5). Its result is in Section 1.1.

How the numbers were made:

- **Stable mIoU**: the mean Validation mIoU over the last 20% of a run's evaluations, logged during training (EMA weights when EMA is on). Weeks 1 and 2 decide on it.
- **Pooled mIoU of a saved prediction**: `scripts/evaluate.py` on the Validation predictions of one inference mode (`plain`, `tta`, `slide`, `tta_slide`). Weeks 3 and 4 and the final comparisons use it.
- **Decision rules**: [evaluation.md](evaluation.md), Section 5.4. A recipe option must beat its reference by the seed-noise threshold: 0.0164 for one seed each, 0.0134 for 3-seed means. The final model must beat the control by a paired patient bootstrap whose 95% CI excludes 0.
- **Control**: the B3 recipe (SegFormer MiT-B2) retrained with seeds 42–44 (`t1_sf2_r0_sd42`–`44`, best.pt, no TTA). Its pooled mIoU is 0.471, 0.466 and 0.456 (mean 0.464).

The raw files behind every table are in [`results/`](../results/) (Section 10).

## 1. Final model: `ens_w4`

`outputs/final` holds `ens_w4`, published by the week-4 runner on 2026-12-12 17:41 after `scripts/decide_final.py` passed both of its checks (Section 6.3). The previous final, `ens_w2b` (Section 5), is kept in `outputs/final_before_w4`.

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

Test was run once, for the two entries fixed on 2026-12-08: `ens_w4` and the control (`t1_sf2_r0_sd42`–`44`, best.pt, `plain`). Each was predicted once with `--final`. They were scored together with `scripts/evaluate.py outputs/final --split test --final --baseline <the 3 control predictions>` on 766 patches (43 ROIs, 29 patients). Nothing was changed after the Test numbers were seen, and no other model was run on Test. The commands and the log are in `results/test/` (Section 10).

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

**Why Test is lower than Validation.** `ens_w4` drops from 0.625 to 0.565, while the control rises from 0.464 to 0.486. One part is selection: the members were chosen on Validation (Section 11). Most of the drop comes from two rare classes, each decided by few patients (In situ is present in 11 of the 29 Test patients, Normal gland in 9).

- **Normal gland, 0.764 → 0.462.** On TCGA, 533k pixels are predicted Normal gland, but only 47k of them are correct, against 112k true Normal gland pixels (IoU 0.079). On JB and RUMC it holds at 0.669 and 0.646.
- **In situ, 0.227 → 0.271 pooled, but the sources swap.** TCGA rises from 0.010 to 0.336, while RUMC falls from 0.598 to 0.000 and JB from 0.468 to 0.000. RUMC has 834k In situ pixels in Test (17.5% of the split's In situ) and none is predicted correctly. Test In situ is 81.5% TCGA, so the pooled IoU follows TCGA.

Confusion matrix on Test (rows: true class; columns: predicted class; % of each row):

| True class | Other | Invasive | In situ | Normal gland |
|---|--:|--:|--:|--:|
| Other | **90.8** | 8.4 | 0.2 | 0.6 |
| Invasive | 15.0 | **84.3** | 0.7 | 0.1 |
| In situ | 22.2 | 47.6 | **30.1** | 0.1 |
| Normal gland | 20.8 | 7.7 | 0.0 | **71.5** |

As on Validation (Section 8), In situ is the weakest class: 30% of its pixels are found and 48% are called Invasive.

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

## 7. Against the control (Validation)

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

## 8. Where `ens_w4` still fails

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

## 9. Comparison with the other branches

On 2026-12-16 the repository has five other experiment branches. None is merged into `main`. This section compares their best entries with `ens_w4`, for the report only. The final model was fixed before Test (Section 1.1), and Test is used up, so nothing here changes it.

| Branch | Model | Best entry | Validation mIoU | Test mIoU |
|---|---|---|--:|--:|
| `results-w4` (this page) | UNI2-h + H-optimus-0, 2-model ensemble, `tta` | `ens_w4` | 0.625 | 0.565 |
| `exp/segnext-fusion` | 7-model ensemble (Section 9.3) | `N_final_v3_ensemble` | 0.628 | 0.596 |
| `exp/b3-mods-v2` | SegFormer MiT-B2 (B3) + class-aware sampling + HED, with the settings of `b2_m13_samp_hed` | `m1m3_b2recipe`, 3 seeds | 0.514 | — |
| `exp/b3` | SegFormer MiT-B2 + CE + Dice + HED | `b3_m2_m3`, seed 42 | 0.505 | — |
| `b2-experiments` | DeepLabV3+ R34 (B2) + class-aware sampling + HED | `b2_m13_samp_hed`, 3 seeds | 0.481 | — |
| `b1-experiments` | U-Net R34 (B1) + class-aware sampling + HED + colour jitter | `ud4`, seed 42 | 0.475 | — |
| Control | SegFormer MiT-B2, B3 recipe | `t1_sf2_r0`, 3 seeds | 0.464 | 0.486 |

For the four `b` branches the number is the best-epoch Validation mIoU from training (the mean over seeds where there are 3). `b1-experiments` reports numbers from the training log only. The other three also scored saved predictions (best epoch, `plain`) with `scripts/evaluate.py`; Section 9.2 uses those. Only `results-w4` and `exp/segnext-fusion` have Test scores, and they were made differently (Section 9.3).

### 9.1 Is the comparison like for like?

- **Same pixels.** In the confusion matrices saved by `exp/segnext-fusion`, the ground-truth pixel count of every class equals ours on both splits (Validation 144,239,542 pixels, Test 144,221,316). The `b` branches use this repository's data code and `scripts/evaluate.py` from `main`, so they score the same pixels.
- **Same formulas.** `exp/segnext-fusion` sums the confusion matrix over all valid pixels before it averages the 4 classes. Its per-ROI mIoU leaves out a class that is absent from both truth and prediction. Both match `src/evaluation.py`. Section 9.3 recomputes its metrics from its confusion matrices with our formulas, and the results match the numbers in its README.
- **Not the same kind of entry.** The `b` branches report single models without TTA. `ens_w4` and `exp/segnext-fusion` are ensembles with TTA. The tables compare each branch's best final entry, not recipes.

### 9.2 Against the U-Net, DeepLabV3+ and SegFormer branches (Validation)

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

### 9.3 Against `exp/segnext-fusion`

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

The branch does not isolate which of these gives the In situ gain. Its Midnight-12k and Kaiko ViT-B/8 entries alone reach In situ IoU 0.37–0.38 on Validation. The week-4 encoders reach 0.18–0.19 (3-seed means, Section 6.1). Any model built on these ideas can be compared on Validation only (Section 11).

## 10. Files and how to reproduce

`results/` holds the small files behind this page. Predictions and weights are not in git. Weights are kept outside the repository. The checkpoints Test used (the members of `ens_w4` and the 3 control seeds) stay on the GPU machine, as do the Test predictions (`outputs/final/pred_test/`, `outputs/t1_sf2_r0_sd4X/pred_test_plain/`). One checkpoint per run is in a private Hugging Face repository. Weights fine-tuned from UNI2-h or Virchow2 must not be shared (CC-BY-NC-ND 4.0), so `ens_w4` cannot be published as weights.

| Path | Contents | Made by |
|---|---|---|
| `results/runner/runs.csv` | One row per run (194): stable / best / last mIoU, per-class IoU, epochs, time, memory | `scripts/runner.py` |
| `results/runner/LEADERBOARD.md` | Runs sorted by stable mIoU, and the current ensemble | `scripts/runner.py` |
| `results/runner/decisions.md`, `decisions.json` | Every automatic decision with its numbers | `plan.py`, `plan_w2.py`, `plan_w3.py`, `plan_w4.py` |
| `results/runner/benchmark.json` | Speed and memory per model family | `scripts/benchmark.py` |
| `results/run_configs/*.yaml` | Merged config of each run (paths made relative to the repository) | the planners, via `configs/exp/` |
| `results/ensembles/<name>/` | `ensemble.json` (members, bias, honest bias check, candidate scores) and `metrics_validation.json` for `ens_a`, `ens_b`, `ens_w2a`, `ens_w2b`, `ens_w3`, `ens_w4`, and `final` (= `ens_w4`) | `scripts/ensemble.py` |
| `results/evaluation/main_tol16.*` | Full metric panel of 31 sources (9 week-2 option groups × 3 seeds, `ens_w2a`, 3 control seeds), with Kendall τ (evaluation.md, Section 7) | `scripts/evaluate.py` |
| `results/evaluation/control_cpu.json`, `tol4.*`, `tol48.*` | Control panel; boundary F1 at 4 and 48 px | `scripts/evaluate.py` |
| `results/evaluation/w3_tol16.*`, `w3_vs_w2b.*` | Panel with the week-3 models; first w3-vs-w2b comparison (published versions, not like for like) | `scripts/evaluate.py` |
| `results/final_model/w3_vs_w2b_{nobias,bias}.*`, `vs_control.*` | Section 5 like-for-like comparison and Section 7 | `run_compare.sh` |
| `results/final_model/nested_select.*` | Section 5 re-selection on patient halves | `nested_select.py` |
| `results/final_model/combo_*` | Section 5 weighted combination | `combo_w2b_w3.py`, `run_combo.sh` |
| `results/inference_w4/` | Week-4 `tta` metrics of every week-4 run and of Phikon-v2 seeds 42–44 (per class, per source, bootstrap CI), and `summary.csv` (Section 6.1, 6.2) | `scripts/predict.py` |
| `results/decide_w4/report.md`, `decision.json` | Section 6.3 checks A and B | `scripts/decide_final.py` |
| `results/evaluation/w4_final_panel.json` | Full metric panel of `ens_w4`, `ens_w2b` and the 3 control seeds, with paired deltas (Section 1) | `scripts/evaluate.py outputs/final outputs/final_before_w4 --baseline t1_sf2_r0_sd4{2,3,4}:best` |
| `results/final_model/w4_error_analysis.{json,py}`, `docs/figures/w4_predictions_*.jpg` | Section 8 confusion matrix, per-source In situ, example ROIs (CPU only, from saved predictions) | `w4_error_analysis.py` |
| `results/test/evaluation_test.json` | Section 1.1: full Test panel of `ens_w4` and the 3 control seeds, with paired deltas | `scripts/evaluate.py outputs/final --split test --final --baseline outputs/t1_sf2_r0_sd4{2,3,4}/pred_test_plain` |
| `results/test/final_metrics_test.json`, `control_sd4X_metrics_test_plain.json` | Test metrics written at prediction time | `scripts/ensemble.py apply`, `scripts/predict.py` (`--final`) |
| `results/test/run_test.sh`, `run.log` | The Test run as executed on 2026-12-16 (each step once, stop at the first failure) and its log | — |
| `results/test/test_error_analysis.{py,json}`, `test_vs_validation.txt`, `digest_test.py` | Section 1.1 confusion matrix, per-source pixels, and Validation-vs-Test digest (CPU only, from saved predictions) | `test_error_analysis.py`, `digest_test.py` |
| `results/branches/compare_branches.{py,txt}` | Section 9.3: `ens_w4` against the `exp/segnext-fusion` ensembles, recomputed from both sides' confusion matrices and per-ROI scores (standard library only) | `git fetch origin exp/segnext-fusion`, then `python results/branches/compare_branches.py` |

Section 9.2 copies its numbers from the READMEs of the `b` branches (`README.md`; on `exp/b3`, `README_B3.md` and `docs/b3_validation_seed42*`).

The scripts in `results/final_model/` are copies of what ran on the GPU machine. They ran in working directories next to the repository (`~/evalcheck`, `~/evalcheck2`) that link to its `data/` and `outputs/`, so they hold those paths. `w4_error_analysis.py` reads the repository at `~/ML2026-Pathology-Segmentation` and writes to `~/deck_fig`.

To rerun the experiments (each is safe to restart; finished runs are skipped):

```bash
DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh            # week 1 (scripts/plan.py)
PLAN=w2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 2 (scripts/plan_w2.py)
PLAN=w3 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 3 (scripts/plan_w3.py)
PLAN=w4 W4_MODELS=hibou,hopt0,uni2h,vir2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh  # week 4 (scripts/plan_w4.py)
```

## 11. Known issues

- **ROI crops without `samp` are not uniform.** A recipe with `roicrop` sets `roi_crop_mix` to `{uniform: 1.0}`, but merging with the config defaults keeps `insitu: 0.25` and `normal: 0.25`. Crops are therefore centred 2/3 at random, 1/6 on In situ and 1/6 on Normal gland. Every comparison above used the same code, so it is left unchanged. Describe the sampling this way when writing up the method.
- **Selection on Validation.** Recipe options, ensemble members, class biases and the final model were all chosen on Validation, so Validation scores of the chosen models are optimistic. Test (Section 1.1) is the confirmation: `ens_w4` scores 0.565 there, against 0.625 on Validation.
- **Members picked on Validation.** Both `ens_w4` members are seed 43: UNI2-h's best seed (0.618; the other seeds score 0.582 and 0.575) and H-optimus-0's weakest (0.578; 0.603 and 0.596). Greedy selection picked the pair that combines best on Validation. Check B (Section 6.3) shows the pool stays ahead when selection is redone on other patients, but the published 0.625 still includes the luck of this choice.
- **H-optimus-0 trains at batch 8 × 2.** It sees the same 16 images per optimizer step, but the decoder's BatchNorm sees 8 at a time. The other encoders use batch 16.
- **Test is used up.** Test was run once on 2026-12-16 (Section 1.1). Any later model can be compared on Validation only. Running it on Test as well would break the rule of Section 5.5.
- **Still to do:** ROI stitching.

## 12. Next steps (planned, not run)

The week-5 plan aims at TCGA In situ (Section 8). On Test, In situ failed on RUMC and JB instead, while TCGA In situ improved (Section 1.1), so the target is In situ in general, not one source. Test is used up, so a week-5 model can only be compared on Validation. Nothing in the plan has been queued.

- **Other PFMs:** CONCH (vision-language pretraining), and the 1.1B models Prov-GigaPath and H-optimus-1. Each needs its Hugging Face terms accepted first.
- **More context:** the best encoder with a larger field of view (1024 px native context, or scale 0.5 as in week 3), since In situ vs Invasive depends on the whole duct.
- The plan needs about 21 GPU hours and about 130 GB of free disk on the GPU machine.
- **From `exp/segnext-fusion`** (Section 9.3), not in the plan yet: its hierarchical loss with an In situ vs Invasive term, and TTA at two scales (1.0 and 0.75), on the week-4 encoders.
