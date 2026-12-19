# Cheap ablations of ens_w6 (Validation, no bias)

U = UNI2-h base, H = H-optimus-0 base (512 px, 6 epochs), C = UNI2-h 1024 px + subtype loss; numbers are seeds. ens_w6 = U43 + H43 (tta, averaged) with the In situ share inside the tumour from the mean of C42-44 (tta).
Reproduced: ens_w6 0.6549, ens_w4 0.6254. Paired patient bootstrap, 2000 resamples.

## A1. Leave one part out (Δ vs ens_w6)

| Option | mIoU | Δ vs ens_w6 (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS | RUMC mIoU / IS | TCGA mIoU / IS |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens_w6 (final) | 0.6549 |  | 0.816 | 0.694 | 0.344 | 0.765 | 0.345 | 0.794 / 0.686 | 0.732 / 0.602 | 0.562 / 0.198 |
| ens_w4 (= ens_w6 without the fusion) | 0.6254 | -0.0295 (-0.080 to +0.018) | 0.816 | 0.693 | 0.227 | 0.764 | 0.533 | 0.736 / 0.468 | 0.731 / 0.598 | 0.515 / 0.010 |
| without H-optimus-0 (U43 + fusion) | 0.6408 | -0.0141 (-0.027 to -0.004) | 0.811 | 0.687 | 0.337 | 0.727 | 0.342 | 0.785 / 0.665 | 0.711 / 0.574 | 0.541 / 0.196 |
| without UNI2-h (H43 + fusion) | 0.6280 | -0.0269 (-0.113 to +0.014) | 0.818 | 0.698 | 0.334 | 0.662 | 0.347 | 0.694 / 0.517 | 0.738 / 0.603 | 0.571 / 0.199 |
| UNI2-h U43 alone | 0.6177 | -0.0373 (-0.091 to +0.012) | 0.811 | 0.688 | 0.244 | 0.727 | 0.503 | 0.791 / 0.686 | 0.711 / 0.570 | 0.494 / 0.010 |
| H-optimus-0 H43 alone | 0.5781 | -0.0768 (-0.186 to +0.005) | 0.819 | 0.692 | 0.141 | 0.661 | 0.627 | 0.553 / 0.000 | 0.694 / 0.477 | 0.524 / 0.008 |
| In situ share from C42 only (no 3-seed mean) | 0.6454 | -0.0095 (-0.054 to +0.021) | 0.816 | 0.680 | 0.320 | 0.765 | 0.314 | 0.782 / 0.648 | 0.732 / 0.603 | 0.556 / 0.191 |
| In situ share from C43 only (no 3-seed mean) | 0.6473 | -0.0076 (-0.021 to +0.002) | 0.816 | 0.688 | 0.320 | 0.765 | 0.354 | 0.758 / 0.568 | 0.732 / 0.601 | 0.555 / 0.176 |
| In situ share from C44 only (no 3-seed mean) | 0.6571 | +0.0022 (-0.001 to +0.006) | 0.816 | 0.695 | 0.352 | 0.765 | 0.338 | 0.801 / 0.708 | 0.732 / 0.602 | 0.564 / 0.208 |
| In situ models as plain members (U43 + H43 + C mean3, no fusion) | 0.6163 | -0.0387 (-0.094 to +0.012) | 0.819 | 0.695 | 0.259 | 0.692 | 0.489 | 0.736 / 0.589 | 0.730 / 0.619 | 0.512 / 0.033 |
| In situ models alone (C mean3) | 0.6080 | -0.0469 (-0.095 to -0.020) | 0.816 | 0.681 | 0.341 | 0.594 | 0.341 | 0.691 / 0.544 | 0.698 / 0.647 | 0.527 / 0.200 |

## A2. Seed luck: all 9 (U seed, H seed) pairs

| | U42+H42 | U42+H43 | U42+H44 | U43+H42 | U43+H43 | U43+H44 | U44+H42 | U44+H43 | U44+H44 | mean ± sd | rank of U43+H43 | mean of pairs − published (95% CI) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ens_w4 | 0.5932 | 0.6004 | 0.5909 | 0.6185 | 0.6254 | 0.6210 | 0.5924 | 0.6018 | 0.5938 | 0.6042 ± 0.0137 | 1 of 9 | -0.0213 (-0.051 to -0.001) |
| ens_w6 | 0.6355 | 0.6445 | 0.6318 | 0.6492 | 0.6549 | 0.6458 | 0.6327 | 0.6461 | 0.6312 | 0.6413 ± 0.0087 | 1 of 9 | -0.0136 (-0.038 to -0.001) |

No seed choice at all (every seed averaged):

- ens_w4, every seed averaged (U mean3 + H mean3): 0.6061; vs the published version -0.0193 (-0.054 to +0.001); vs ens_w6 -0.0488 (-0.106 to +0.004); In situ 0.183, Normal 0.733
- ens_w6, every seed averaged (U mean3 + H mean3 + fusion): 0.6466; vs the published version -0.0083 (-0.031 to +0.002); vs ens_w6 -0.0083 (-0.031 to +0.002); In situ 0.339, Normal 0.737

## A3. Two encoders or just two models (plain averaging, no fusion)

- Single models (6): mean 0.5918 (U42 0.5818, H42 0.6026, U43 0.6177, H43 0.5781, U44 0.5753, H44 0.5955)
- Same-encoder pairs (6): mean 0.6022 (U42+U43 0.6077, U42+U44 0.5809, U43+U44 0.6047, H42+H43 0.6102, H42+H44 0.6053, H43+H44 0.6044)
- Cross pairs U+H (9): mean 0.6042
- Same-encoder pair − single model: +0.0103 (+0.001 to +0.022)
- Cross pair − single model: +0.0123 (+0.003 to +0.025)
- **Cross pair − same-encoder pair: +0.0020 (-0.001 to +0.005)**; In situ -0.0086 (-0.019 to +0.000), Normal +0.0145 (+0.003 to +0.031)

## A4. TTA (8 flips/rotations) against plain

| Model | plain | tta | plain − tta (95% CI) | In situ plain / tta | Normal plain / tta |
|---|--:|--:|--:|--:|--:|
| UNI2-h U43 plain (vs UNI2-h U43 alone) | 0.6124 | 0.6177 | -0.0053 (-0.015 to +0.000) | 0.241 / 0.244 | 0.717 / 0.727 |
| H-optimus-0 H43 plain (vs H-optimus-0 H43 alone) | 0.5801 | 0.5781 | +0.0020 (-0.006 to +0.016) | 0.139 / 0.141 | 0.673 / 0.661 |
| In situ model C42 plain (vs In situ model C42 tta) | 0.6087 | 0.6090 | -0.0003 (-0.014 to +0.011) | 0.329 / 0.321 | 0.628 / 0.636 |
| In situ model C43 plain (vs In situ model C43 tta) | 0.5875 | 0.5873 | +0.0002 (-0.011 to +0.014) | 0.309 / 0.309 | 0.551 / 0.545 |
| In situ model C44 plain (vs In situ model C44 tta) | 0.5938 | 0.6004 | -0.0066 (-0.015 to +0.000) | 0.341 / 0.346 | 0.545 / 0.560 |
| ens_w4 plain (vs ens_w4 (= ens_w6 without the fusion)) | 0.6143 | 0.6254 | -0.0112 (-0.021 to -0.003) | 0.196 / 0.227 | 0.757 / 0.764 |
| ens_w6 all plain (vs ens_w6 (final)) | 0.6542 | 0.6549 | -0.0008 (-0.012 to +0.008) | 0.353 / 0.344 | 0.757 / 0.765 |
| ens_w6 members plain, In situ models tta (vs ens_w6 (final)) | 0.6518 | 0.6549 | -0.0031 (-0.008 to +0.001) | 0.344 / 0.344 | 0.757 / 0.765 |
| ens_w6 members tta, In situ models plain (vs ens_w6 (final)) | 0.6573 | 0.6549 | +0.0023 (-0.007 to +0.011) | 0.354 / 0.344 | 0.765 / 0.765 |
