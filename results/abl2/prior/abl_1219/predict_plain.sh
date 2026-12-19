#!/bin/bash
# A4 (TTA ablation): Validation plain predictions (final.pt) of the 5 ens_w6 models; tta probs already exist.
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1
for run in w_uni2h_e6_lr5e-05_base_sd43 w_hopt0_e6_lr5e-05_base_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44; do
  [[ -f outputs/$run/probs_validation_plain.npy ]] && continue
  echo "== $(date "+%F %T") predict $run plain"
  .venv/bin/python scripts/predict.py --run $run --ckpt final --split validation --mode plain --save-probs 2>&1 | grep -v -i warning
done
echo "== $(date "+%F %T") plain done"
