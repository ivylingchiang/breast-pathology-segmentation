## Selection on half the patients, scored on the other half (20 halves, 4x subsampled)

| Pool | Selected on A, scored on A | Scored on B, no bias | Scored on B, bias fitted on A | Published members on B (in-sample) |
|---|--:|--:|--:|--:|
| w2b (46 candidates) | 0.5813 ± 0.0322 | 0.4763 ± 0.0543 | 0.4889 ± 0.0533 | 0.5309 ± 0.0598 |
| w3 (78 candidates) | 0.5934 ± 0.0400 | 0.4727 ± 0.0536 | 0.4864 ± 0.0562 | 0.5484 ± 0.0646 |

w3 − w2b on B, no bias: mean -0.0036, SD 0.0337, w3 ahead in 11 of 20 halves

w3 − w2b on B, bias fitted on A: mean -0.0024, SD 0.0305, w3 ahead in 11 of 20 halves

w3 − w2b on B, published members: mean +0.0174, SD 0.0117, w3 ahead in 19 of 20 halves

Ensemble sizes chosen on A (1..5 members): {'w2b': [1, 7, 6, 5, 1], 'w3': [2, 7, 4, 2, 5]}
