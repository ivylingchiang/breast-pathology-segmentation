# v3 + the In situ filter: TEST measurement of the Validation pick (A=10000, t=0.6); A=2000, t=0.8 (ens_w6 setting) also shown

v3 alone reproduced: 0.595529; filtered ens_w6 reproduced: 0.594815. Share = v3's own p(IS)/(p(IS)+p(Inv)). 
| Option | mIoU | Δ vs v3 (95% CI) | Δ vs ens_w6 (95% CI) | In situ | Normal | IS→Inv | per-ROI mIoU | Δ per-ROI vs v3 (95% CI) | Δ per-ROI vs ens_w6 (95% CI) | worst-10% ROI | In situ lesion F1 | found / predicted In situ regions | JB mIoU (IS) | RUMC mIoU (IS) | TCGA mIoU (IS) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| v3 alone | 0.5955 |  | +0.0007 (-0.0622 to +0.0525) | 0.339 | 0.466 | 0.428 | 0.680 |  | -0.029 (-0.064 to +0.003) | 0.301 | 0.450 | 13 / 32 | 0.551 (0.000) | 0.503 (0.000) | 0.545 (0.415) |
| v3 + filter A=10000, t=0.6 | 0.5891 | -0.0065 (-0.0310 to +0.0282) | -0.0058 (-0.0677 to +0.0483) | 0.313 | 0.464 | 0.490 | 0.702 | +0.022 (+0.002 to +0.046) | -0.007 (-0.034 to +0.017) | 0.298 | 0.523 | 13 / 15 | 0.562 (0.000) | 0.503 (0.000) | 0.535 (0.377) |
| v3 + filter A=2000, t=0.8 | 0.5985 | +0.0030 (-0.0318 to +0.0975) | +0.0037 (-0.0615 to +0.0885) | 0.356 | 0.457 | 0.491 | 0.712 | +0.032 (+0.011 to +0.058) | +0.003 (-0.025 to +0.027) | 0.341 | 0.581 | 12 / 10 | 0.562 (0.000) | 0.503 (0.000) | 0.548 (0.432) |
| ens_w6 (filtered, reference) | 0.5948 |  |  | 0.384 | 0.460 | 0.308 | 0.709 |  |  | 0.311 | 0.545 | 15 / 27 | 0.531 (0.000) | 0.607 (0.173) | 0.510 (0.438) |

ROIs whose mIoU changes by more than 0.005:

| Option | ROI | source | In situ in truth | ROI mIoU v3 → option | In situ IoU v3 → option |
|---|---|---|---|--:|--:|
| v3 + filter A=10000, t=0.6 | roi_0261 | TCGA | yes | 0.276 → 0.230 | 0.165 → 0.000 |
| v3 + filter A=10000, t=0.6 | roi_0078 | TCGA | no | 0.404 → 0.418 | 0.000 → 0.000 |
| v3 + filter A=10000, t=0.6 | roi_0251 | TCGA | no | 0.330 → 0.440 | 0.000 → – |
| v3 + filter A=10000, t=0.6 | roi_0056 | RUMC | no | 0.423 → 0.564 | 0.000 → – |
| v3 + filter A=10000, t=0.6 | roi_0244 | JB | no | 0.408 → 0.578 | 0.000 → – |
| v3 + filter A=10000, t=0.6 | roi_0085 | JB | no | 0.652 → 0.903 | 0.000 → – |
| v3 + filter A=10000, t=0.6 | roi_0112 | TCGA | no | 0.599 → 0.899 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0261 | TCGA | yes | 0.276 → 0.230 | 0.165 → 0.000 |
| v3 + filter A=2000, t=0.8 | roi_0005 | TCGA | yes | 0.540 → 0.535 | 0.835 → 0.824 |
| v3 + filter A=2000, t=0.8 | roi_0236 | TCGA | yes | 0.437 → 0.463 | 0.733 → 0.738 |
| v3 + filter A=2000, t=0.8 | roi_0251 | TCGA | no | 0.330 → 0.440 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0061 | TCGA | no | 0.352 → 0.469 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0167 | RUMC | no | 0.284 → 0.416 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0056 | RUMC | no | 0.423 → 0.564 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0244 | JB | no | 0.408 → 0.578 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0078 | TCGA | no | 0.404 → 0.579 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0085 | JB | no | 0.652 → 0.903 | 0.000 → – |
| v3 + filter A=2000, t=0.8 | roi_0112 | TCGA | no | 0.599 → 0.899 | 0.000 → – |
