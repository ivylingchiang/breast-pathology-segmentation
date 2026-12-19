#!/bin/bash
# Week 6: Test predictions for the Validation-selected fusion (ens_w4 members + 3 c1024+subtype seeds), tta, probs saved.
# Writes only to ~/w6/test_outputs; outputs/final (the 12/16 Test run) is not touched.
cd ~/ML2026-Pathology-Segmentation
export HF_HUB_OFFLINE=1
for run in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44; do
  echo "== $(date +%T) $run"
  .venv/bin/python scripts/predict.py --run $run --ckpt final --split test --mode tta --final --save-probs --out-root ~/w6/test_outputs 2>&1 | grep -v -i warning
done
echo "== $(date +%T) all done"
