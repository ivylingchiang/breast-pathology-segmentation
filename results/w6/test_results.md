# Validation-selected fusion on Test (ens_w4 + In situ share from 3 c1024 + subtype-loss seeds, a = 1)

ens_w4 rebuilt on Test: 0.5649 (outputs/final/metrics_test.json, 12/16: 0.5648932465974059)

| Split | Model | mIoU (95% CI) | Other | Invasive | In situ | Normal | IS→Inv | JB mIoU | RUMC mIoU | TCGA mIoU | TCGA In situ |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| validation | ens_w4 | 0.6254 (0.528–0.698) | 0.816 | 0.693 | 0.227 | 0.764 | 0.533 | 0.736 | 0.731 | 0.515 | 0.010 |
| validation | fusion | 0.6549 (0.556–0.727) | 0.816 | 0.694 | 0.344 | 0.765 | 0.345 | 0.794 | 0.732 | 0.562 | 0.198 |
| test | ens_w4 | 0.5649 (0.453–0.675) | 0.831 | 0.697 | 0.271 | 0.462 | 0.476 | 0.532 | 0.565 | 0.482 | 0.336 |
| test | fusion | 0.5893 (0.474–0.688) | 0.831 | 0.699 | 0.366 | 0.462 | 0.295 | 0.576 | 0.605 | 0.503 | 0.417 |

Paired patient bootstrap, fusion − ens_w4 (2000 resamples):

- validation: mIoU +0.0295 (-0.0182 to +0.0801, P(no gain) 0.117), IoU_0 -0.0000 (-0.0003 to +0.0001, P(no gain) 0.635), IoU_1 +0.0007 (-0.0193 to +0.0223, P(no gain) 0.453), IoU_2 +0.1169 (-0.0575 to +0.3058, P(no gain) 0.097), IoU_3 +0.0004 (-0.0003 to +0.0017, P(no gain) 0.173)
- test: mIoU +0.0245 (-0.0374 to +0.0517, P(no gain) 0.105), IoU_0 -0.0003 (-0.0007 to -0.0001, P(no gain) 0.997), IoU_1 +0.0022 (-0.0124 to +0.0197, P(no gain) 0.397), IoU_2 +0.0956 (-0.1452 to +0.1921, P(no gain) 0.103), IoU_3 +0.0003 (-0.0007 to +0.0015, P(no gain) 0.281)
