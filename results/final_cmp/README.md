# Final comparison of the two tracks: `ens_w6` (filtered) vs `exp/segnext-fusion` v3

2026-12-19. Both models were chosen on Validation and had already been measured on Test once each (`ens_w6` with the In situ filter: 2026-12-19; v3: Kevin's frozen ensemble). This folder only adds the full metric panel, paired patient-bootstrap CIs and stitched ROI figures. Nothing is chosen here.

- v3 predictions: argmax of Kevin's float16 probabilities (Release `v3-ensemble-probs`), written as one PNG per patch in our file names (`make_v3_png.py`). Valid pixels match exactly: Validation 144,239,542, Test 144,221,316.
- Scores: `scripts/evaluate.py` (1000-sample patient bootstrap; paired for the differences). Stitching: `scripts/stitch_rois.py`; stitched GT equals the provided ROI masks for 46/46 and 43/43 ROIs.
- Run on the GPU machine with `run_cmp.sh` (CPU only), outputs in `~/final_cmp`.

## Pooled and per-case metrics

| Metric | `ens_w6` Val | v3 Val | Δ Val (95% CI) | `ens_w6` Test | v3 Test | Δ Test (95% CI) |
|---|--:|--:|--:|--:|--:|--:|
| **mIoU** | **0.665** | 0.628 | +0.037 (−0.049 to +0.137) | **0.595** | **0.596** | −0.001 (−0.052 to +0.062) |
| IoU Other / Invasive | 0.816 / 0.703 | 0.814 / 0.702 | | 0.830 / 0.706 | 0.855 / 0.722 | |
| IoU In situ | 0.376 | 0.368 | +0.008 | 0.384 | 0.339 | +0.045 (−0.043 to +0.188) |
| IoU Normal gland | 0.765 | 0.629 | +0.136 (−0.041 to +0.346) | 0.460 | 0.466 | −0.006 |
| In situ→Invasive (lower is better) | 0.362 | 0.267 | +0.095 | 0.308 | 0.428 | −0.120 (−0.223 to +0.005) |
| Tumour Dice | 0.838 | 0.836 | +0.003 | 0.844 | 0.867 | −0.023 (−0.064 to +0.004) |
| Per-ROI mIoU | 0.710 | 0.669 | **+0.041 (+0.006 to +0.091)** | 0.709 | 0.680 | +0.029 (−0.003 to +0.064) |
| Per-patient mIoU | 0.698 | 0.639 | **+0.059 (+0.011 to +0.113)** | 0.670 | 0.652 | +0.019 (−0.016 to +0.056) |
| Worst-10% ROI mIoU | 0.375 | 0.307 | **+0.068 (+0.002 to +0.107)** | 0.311 | 0.301 | +0.010 |
| Boundary F1 (16 px) | 0.574 | 0.518 | +0.056 | 0.509 | 0.479 | +0.030 |
| In situ lesion F1 | 0.500 | 0.322 | | 0.545 | 0.450 | |
| Normal gland lesion F1 | 0.693 | 0.633 | | 0.641 | 0.545 | |
| Δ mIoU vs control (B3, 3 seeds) | +0.201 (+0.113 to +0.275) | +0.164 (+0.035 to +0.261) | | +0.109 (+0.015 to +0.188) | +0.110 (+0.030 to +0.180) | |

Per source (from `~/k123/diag_v3.md`): on Validation `ens_w6` is ahead on JB and RUMC (In situ 0.72 vs 0.15 and 0.60 vs 0.39), v3 on TCGA In situ (0.39 vs 0.22). On Test, v3 is ahead on TCGA (Normal gland 0.195 vs 0.079), `ens_w6` on RUMC (In situ 0.173 vs 0.000, Normal 0.637 vs 0.442); both score 0.000 on JB In situ.

## Size

| Model | Models | Parameters | Inference |
|---|--:|--:|---|
| `ens_w6` | 5 (UNI2-h ×4, H-optimus-0) | 3.91B (`params.txt`, from the final.pt files) | 8-way TTA per model, per 512 px patch; ROI filter after stitching |
| v3 | 7 | 2.19B (Kevin's write-up) | sliding window, 5 members at scales 1.0 + 0.75 |
| N10 (v3 track's best single model on Validation, reference) | 1 | 94.7M | sliding window, scales 1.0 + 0.75; Val 0.596, Test 0.595 (Kevin's numbers, no probabilities to bootstrap) |

Inference time was not measured: the GPU was busy with another run.

## Where they differ (stitched ROIs, `rois_*/summary.csv`)

- `ens_w6` ahead: ROIs without In situ where v3 predicts a small In situ area (Validation roi_0114, 0206, 0260; Test JB roi_0244, roi_0091). Per-ROI mIoU scores a predicted absent class as IoU 0, so a few pixels cost a whole ROI. The In situ filter of `ens_w6` was chosen on Validation for exactly this, so its Validation lead on per-case metrics is partly in-sample; on Test it shrinks to +0.019 to +0.029 with CIs that include 0.
- v3 ahead: TCGA In situ that `ens_w6` calls Invasive (Validation roi_0134), TCGA Normal gland (Test roi_0129, roi_0179), and the worst Test ROI, roi_0281 (both fail: 0.134 vs 0.323).

Figures (image | GT | `ens_w6` | v3 | control seed 42 | errors of `ens_w6`): `figures/`.

## Reading

The two tracks tie on Test pooled mIoU (0.595 vs 0.596) and gain the same over the control (+0.109 vs +0.110). `ens_w6` is better per ROI and per patient and has fewer In situ false alarms. Which model calls fewer In situ pixels Invasive flips between the splits (Validation: v3 0.267 vs 0.362; Test: `ens_w6` 0.308 vs 0.428). v3 is better on TCGA Normal gland on Test. They fail in different places, but combining them gave no gain on Validation (K1–K3, `results/k1k2/`, `results/k3/`).

## Follow-up F: the In situ filter of `ens_w6` on v3 (2026-12-19, CPU)

`filter_v3.py` (Validation, chooses) and `filter_v3_test.py` (Test, measures the Validation pick once). Same rule as `scripts/ensemble.py insitu_filter`: on each stitched ROI, In situ components smaller than A px or with mean In situ share below t are relabelled to the best other class. v3 has no separate In situ models, so the share is v3's own p(In situ) / (p(In situ) + p(Invasive)); it is above 0.5 wherever v3 predicts In situ, so t = 0.5 does nothing. Grid A in {0, 1000, 2000, 5000, 10000, 20000, 50000} × t in {0, 0.5, 0.6, 0.7, 0.8}.

| | Val mIoU | Δ vs v3 (95% CI) | Val per-ROI | Δ per-ROI vs v3 (95% CI) | Test mIoU | Δ vs v3 | Test per-ROI | Δ per-ROI vs v3 (95% CI) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| v3 alone | 0.6284 | | 0.669 | | 0.5955 | | 0.680 | |
| + `ens_w6`'s setting as is (A 2000, t 0.8) | 0.5781 | −0.050 (−0.107 to +0.010) | 0.685 | +0.016 (−0.010 to +0.049) | (0.5985) | (+0.003) | (0.712) | (+0.032) |
| **+ filter chosen on Validation (A 10000, t 0.6)** | 0.6375 | +0.009 (−0.001 to +0.030) | 0.694 | **+0.025 (+0.006 to +0.055)** | 0.5891 | −0.007 (−0.031 to +0.028) | 0.702 | **+0.022 (+0.002 to +0.046)** |
| `ens_w6` (filtered), reference | 0.6652 | | 0.710 | | 0.5948 | | 0.709 | |

- `ens_w6`'s thresholds do not carry over: t 0.8 on v3's own share removes real In situ (Validation roi_0194, roi_0134; In situ IoU 0.368 → 0.189). The Test numbers of that row are shown only because the row was computed; it was not chosen.
- Re-chosen on Validation, the share threshold does the work (t 0.6; A hardly matters). Split-half pick: per-ROI +0.021 ± 0.012, ahead 19/20; pooled +0.002 ± 0.017, ahead 15/20.
- On Test the per-ROI gain holds (+0.022, CI excludes 0), the pooled mIoU does not move (−0.007, CI includes 0). The rule generalises as a fix for whole-ROI In situ false alarms (Test roi_0112 0.60 → 0.90, roi_0085 0.65 → 0.90), not as a pooled-mIoU gain, as for `ens_w6`.

## Follow-up H: Kevin's three-level hierarchical loss on our In situ model (run 2026-12-20 to 2026-12-21, not adopted)

`src/losses.py hier_loss` ports `_hierarchical_pathology_loss` of `experiments/segnext_fusion_v3_20261214/tigerseg/objectives.py` (identical values on random inputs, both modes). Configs `hier/configs`: the week-6 c1024 recipe with `loss.hier` 0.25 instead of `loss.subtype` 0.5 ×2; H1 all three terms (N10 setting), H2 the In situ vs Invasive term only (K4 control). 3 seeds each, about 60 min per seed. `hier/run_hier.sh` waits for a free GPU. Question: does the full loss keep the In situ gain of the subtype loss without its Normal gland loss at 1024 px (0.604 → 0.580)? Then as the In situ source of the fusion, against `ens_w6`.

**Result** (`hier/score.md`, made by `hier/score_hier.py`; training log `hier/run.log`; Validation only, against `ens_w7`, the final model by then). As single models the hierarchical loss keeps Normal gland but costs In situ: H1 − C mIoU −0.001, In situ −0.050, Normal gland +0.044. As the In situ source of `ens_w7` every option loses: H1 0.642 (−0.031, −0.080 to −0.002), H2 0.649 (−0.023), C + H1 0.650, C + H2 0.669 (−0.004), against 0.672; split-half picks C in 20 of 20 halves. The loss is TCGA's In situ (0.216 → 0.067 with H1). Not adopted. Details: `docs/results.md` Section 15.5.
