#!/bin/bash
# Wider-view inference for the ens_w4 members (Validation only). Writes to ~/w6/outputs, not outputs/.
cd ~/ML2026-Pathology-Segmentation
export ALLOW_ROI_CONTEXT=1 HF_HUB_OFFLINE=1
for run in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43; do
  for mode in tta_s75 tta_s50; do
    echo "== $(date +%T) $run $mode"
    .venv/bin/python scripts/predict.py --run $run --ckpt final --split validation --mode $mode \
      --save-probs --out-root ~/w6/outputs 2>&1 | grep -v -i warning
  done
done
echo "== $(date +%T) all done"
