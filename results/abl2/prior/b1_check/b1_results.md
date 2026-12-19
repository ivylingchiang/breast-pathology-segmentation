# b1 data-side changes on UNI2-h (Validation, tta, final.pt, no bias)

Each recipe changes only `data.*` against the ens_w4 UNI2-h recipe (`w_uni2h_e6_lr5e-05_base`, same seeds).
Rule for calling a change better (week 2): 3-seed mean mIoU gain > 0.0134.

## Single models (mean of seeds)

| Recipe | seeds | mIoU (sd) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU / IS / Normal | RUMC mIoU / IS / Normal | TCGA mIoU / IS / Normal |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| UNI2-h 512 base (control = ens_w4 recipe) | 3 | 0.5916 (0.0228) | 0.810 | 0.684 | 0.192 | 0.680 | 0.548 | 0.708 / 0.370 / 0.877 | 0.672 / 0.516 / 0.498 | 0.497 / 0.012 / 0.518 |
| + HED + colour (b1 ud4 augs) | 3 | 0.6086 (0.0064) | 0.812 | 0.688 | 0.220 | 0.715 | 0.534 | 0.697 / 0.336 / 0.866 | 0.708 / 0.584 / 0.569 | 0.504 / 0.027 / 0.526 |
| + sampler 6/12 (b1 ud2) | 3 | 0.5634 (0.0098) | 0.807 | 0.676 | 0.132 | 0.639 | 0.612 | 0.591 / 0.085 / 0.752 | 0.651 / 0.435 / 0.524 | 0.503 / 0.001 / 0.559 |
| + sampler 6/12 + HED + colour (b1 ud4) | 3 | 0.5804 (0.0225) | 0.809 | 0.681 | 0.179 | 0.653 | 0.561 | 0.625 / 0.169 / 0.794 | 0.667 / 0.488 / 0.519 | 0.506 / 0.038 / 0.527 |
| + geo (b1 ud5's addition) | 3 | 0.5984 (0.0230) | 0.814 | 0.688 | 0.206 | 0.685 | 0.539 | 0.753 / 0.517 / 0.882 | 0.674 / 0.525 / 0.504 | 0.507 / 0.016 / 0.546 |

Per seed: w_uni2h_e6_lr5e-05_base_sd42: 0.5818 (IS 0.177, N 0.652); w_uni2h_e6_lr5e-05_base_sd43: 0.6177 (IS 0.244, N 0.727); w_uni2h_e6_lr5e-05_base_sd44: 0.5753 (IS 0.155, N 0.661); b1d_uni2h_e6_lr5e-05_hed_sd42: 0.6088 (IS 0.193, N 0.740); b1d_uni2h_e6_lr5e-05_hed_sd43: 0.6148 (IS 0.246, N 0.714); b1d_uni2h_e6_lr5e-05_hed_sd44: 0.6021 (IS 0.220, N 0.690); b1d_uni2h_e6_lr5e-05_samp612_sd42: 0.5724 (IS 0.149, N 0.659); b1d_uni2h_e6_lr5e-05_samp612_sd43: 0.5529 (IS 0.111, N 0.618); b1d_uni2h_e6_lr5e-05_samp612_sd44: 0.5650 (IS 0.137, N 0.639); b1d_uni2h_e6_lr5e-05_samp612+hed_sd42: 0.5916 (IS 0.200, N 0.680); b1d_uni2h_e6_lr5e-05_samp612+hed_sd43: 0.5545 (IS 0.114, N 0.621); b1d_uni2h_e6_lr5e-05_samp612+hed_sd44: 0.5950 (IS 0.225, N 0.657); b1d_uni2h_e6_lr5e-05_geo_sd42: 0.5958 (IS 0.173, N 0.705); b1d_uni2h_e6_lr5e-05_geo_sd43: 0.6226 (IS 0.259, N 0.729); b1d_uni2h_e6_lr5e-05_geo_sd44: 0.5769 (IS 0.187, N 0.622)

## Difference of seed means vs control (patient bootstrap 95% CI)

| Recipe | seeds | mIoU | verdict | In situ | Normal | IS→Inv | JB mIoU | RUMC mIoU | TCGA mIoU | TCGA Normal | TCGA In situ |
|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| + HED + colour (b1 ud4 augs) | 3 vs 3 | +0.0170 (-0.002 to +0.043) | better | +0.0278 (-0.004 to +0.078) | +0.0347 (-0.012 to +0.104) | -0.0138 (-0.044 to +0.007) | -0.0105 (-0.017 to +0.003) | +0.0366 (-0.005 to +0.068) | +0.0071 (+0.001 to +0.022) | +0.0082 (-0.002 to +0.013) | +0.0148 (-0.004 to +0.073) |
| + sampler 6/12 (b1 ud2) | 3 vs 3 | -0.0282 (-0.056 to +0.005) | within noise | -0.0597 (-0.135 to +0.000) | -0.0412 (-0.114 to +0.045) | +0.0637 (+0.003 to +0.154) | -0.1170 (-0.124 to -0.002) | -0.0205 (-0.077 to +0.020) | +0.0057 (-0.016 to +0.030) | +0.0409 (-0.026 to +0.138) | -0.0108 (-0.028 to +0.000) |
| + sampler 6/12 + HED + colour (b1 ud4) | 3 vs 3 | -0.0112 (-0.033 to +0.011) | within noise | -0.0127 (-0.073 to +0.029) | -0.0272 (-0.078 to +0.028) | +0.0127 (-0.023 to +0.072) | -0.0830 (-0.089 to -0.002) | -0.0049 (-0.027 to +0.006) | +0.0086 (-0.013 to +0.033) | +0.0093 (-0.053 to +0.104) | +0.0259 (+0.000 to +0.060) |
| + geo (b1 ud5's addition) | 3 vs 3 | +0.0068 (+0.001 to +0.019) | within noise | +0.0143 (-0.008 to +0.063) | +0.0055 (-0.006 to +0.029) | -0.0090 (-0.060 to +0.029) | +0.0450 (+0.002 to +0.050) | +0.0029 (-0.001 to +0.014) | +0.0095 (-0.004 to +0.023) | +0.0280 (-0.017 to +0.069) | +0.0044 (-0.010 to +0.039) |
