# Results (Validation, weeks 1–3)

This page collects the experiment results up to 2026-12-09 and the choice of the final model. Every number is on the Validation split (29 patients). Test has not been run yet: it is run once per model, on the list fixed before any Test run (the final model and the control; [evaluation.md](evaluation.md), Section 5.5).

How the numbers were made:

- **Stable mIoU**: the mean Validation mIoU over the last 20% of a run's evaluations, logged during training (EMA weights when EMA is on). Weeks 1 and 2 decide on it.
- **Pooled mIoU of a saved prediction**: `scripts/evaluate.py` on the Validation predictions of one inference mode (`plain`, `tta`, `slide`, `tta_slide`). Week 3 and the final comparisons use it.
- **Decision rules**: [evaluation.md](evaluation.md), Section 5.4. A recipe option must beat its reference by the seed-noise threshold: 0.0164 for one seed each, 0.0134 for 3-seed means. The final model must beat the control by a paired patient bootstrap whose 95% CI excludes 0.
- **Control**: the B3 recipe (SegFormer MiT-B2) retrained with seeds 42–44 (`t1_sf2_r0_sd42`–`44`, best.pt, no TTA). Its pooled mIoU is 0.471, 0.466 and 0.456 (mean 0.464).

The raw files behind every table are in [`results/`](../results/) (Section 7).

## 1. Final model: `ens_w2b`

`outputs/final` holds `ens_w2b`, published by the week-2 runner on 2026-12-08 17:41. It was kept after the week-3 comparison (Section 5).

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

The members and the bias were chosen on Validation, so this Validation score is optimistic. The claim against the control is confirmed only if the Test CI also excludes 0.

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

**Ensembles.** `ens_w2a` (after P0) and `ens_w2b` (END) chose the same 2 members (Section 1): mIoU 0.582 with the class bias.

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

## 6. Against the control (Validation)

Paired patient bootstrap against the mean of the 3 control seeds:

| Version | mIoU | Δ mIoU (95% CI) | P(Δ ≤ 0) |
|---|--:|--:|--:|
| `ens_w2b` with bias (**final**) | 0.582 | +0.118 (+0.006 to +0.199) | 0.017 |
| `ens_w2b` without bias | 0.555 | +0.091 (+0.004 to +0.153) | 0.019 |
| `ens_w3` without bias (as built) | 0.577 | +0.112 (+0.012 to +0.193) | 0.013 |
| `ens_w3` with bias | 0.588 | +0.124 (+0.012 to +0.210) | 0.011 |
| Control (3 seeds) | 0.471 / 0.466 / 0.456 | | |

Every version beats the control on Validation. Per-ROI and per-patient mIoU gains are +0.08 to +0.11, and all their CIs exclude 0.

## 7. Files and how to reproduce

`results/` holds the small files behind this page. Predictions and weights are not in git. Weights are kept outside the repository. The 9 checkpoints Test may need (the members of `ens_w2b` and `ens_w3`, and the 3 control seeds) stay on the GPU machine. One checkpoint per run is in a private Hugging Face repository.

| Path | Contents | Made by |
|---|---|---|
| `results/runner/runs.csv` | One row per run (176): stable / best / last mIoU, per-class IoU, epochs, time, memory | `scripts/runner.py` |
| `results/runner/LEADERBOARD.md` | Runs sorted by stable mIoU, and the current ensemble | `scripts/runner.py` |
| `results/runner/decisions.md`, `decisions.json` | Every automatic decision with its numbers | `plan.py`, `plan_w2.py`, `plan_w3.py` |
| `results/runner/benchmark.json` | Speed and memory per model family | `scripts/benchmark.py` |
| `results/run_configs/*.yaml` | Merged config of each run (paths made relative to the repository) | the planners, via `configs/exp/` |
| `results/ensembles/<name>/` | `ensemble.json` (members, bias, honest bias check, candidate scores) and `metrics_validation.json` for `ens_a`, `ens_b`, `ens_w2a`, `ens_w2b`, `ens_w3`, and `final` (= `ens_w2b`) | `scripts/ensemble.py` |
| `results/evaluation/main_tol16.*` | Full metric panel of 31 sources (9 week-2 option groups × 3 seeds, `ens_w2a`, 3 control seeds), with Kendall τ (evaluation.md, Section 7) | `scripts/evaluate.py` |
| `results/evaluation/control_cpu.json`, `tol4.*`, `tol48.*` | Control panel; boundary F1 at 4 and 48 px | `scripts/evaluate.py` |
| `results/evaluation/w3_tol16.*`, `w3_vs_w2b.*` | Panel with the week-3 models; first w3-vs-w2b comparison (published versions, not like for like) | `scripts/evaluate.py` |
| `results/final_model/w3_vs_w2b_{nobias,bias}.*`, `vs_control.*` | Section 5 like-for-like comparison and Section 6 | `run_compare.sh` |
| `results/final_model/nested_select.*` | Section 5 re-selection on patient halves | `nested_select.py` |
| `results/final_model/combo_*` | Section 5 weighted combination | `combo_w2b_w3.py`, `run_combo.sh` |

The scripts in `results/final_model/` are copies of what ran on the GPU machine. They ran in working directories next to the repository (`~/evalcheck`, `~/evalcheck2`) that link to its `data/` and `outputs/`, so they hold those paths.

To rerun the experiments (each is safe to restart; finished runs are skipped):

```bash
DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh            # week 1 (scripts/plan.py)
PLAN=w2 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 2 (scripts/plan_w2.py)
PLAN=w3 DEADLINE="..." ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 3 (scripts/plan_w3.py)
```

## 8. Known issues

- **ROI crops without `samp` are not uniform.** A recipe with `roicrop` sets `roi_crop_mix` to `{uniform: 1.0}`, but merging with the config defaults keeps `insitu: 0.25` and `normal: 0.25`. Crops are therefore centred 2/3 at random, 1/6 on In situ and 1/6 on Normal gland. Every comparison above used the same code, so it is left unchanged. Describe the sampling this way when writing up the method.
- **Selection on Validation.** Recipe options, ensemble members, class biases and the final model were all chosen on Validation, so Validation scores of the chosen models are optimistic. Test is the confirmation.
- **Still to do:** Test (final model and control, once each with `--final`; commands in [evaluation.md](evaluation.md), Section 6) and ROI stitching.
