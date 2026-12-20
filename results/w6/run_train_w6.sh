#!/bin/bash
# Week 6 (In situ): UNI2-h with the In situ vs Invasive loss term, Validation only. Test is never touched.
#   stage 1: 512 px patches (week-4 D recipe) + subtype 0.5, In situ weight 2       3 seeds, ~25 min each
#   stage 2: 1024 px ROI crops (week-5 c1024 recipe) + the same loss                3 seeds, ~60 min each
# Each run: train (resumes from last.pt if interrupted; skipped once summary.json exists), then
# predict final.pt with tta and save probs (outputs/<run>/probs_validation_tta.npy), like the runner.
# Usage: bash ~/w6/run_train_w6.sh [1|2|12]   (default 12)
cd ~/ML2026-Pathology-Segmentation
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
STAGES=${1:-12}
runs=()
[[ $STAGES == *1* ]] && runs+=(w6_uni2h_e6_lr5e-05_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_subtype0.5w2_sd43 w6_uni2h_e6_lr5e-05_subtype0.5w2_sd44)
[[ $STAGES == *2* ]] && runs+=(w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd42 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd43 w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd44)
for run in "${runs[@]}"; do
  free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
  if (( free < 25 )); then echo "== $(date '+%F %T') PAUSED: only ${free} GB free"; exit 2; fi
  if [[ ! -f outputs/$run/summary.json ]]; then
    echo "== $(date '+%F %T') train $run"
    .venv/bin/python scripts/train.py --config ~/w6/configs/$run.yaml 2>&1 | grep -v -i warning
    rc=${PIPESTATUS[0]}
    if (( rc != 0 )); then echo "== $(date '+%F %T') FAIL train $run (exit $rc)"; continue; fi
  fi
  if [[ ! -f outputs/$run/probs_validation_tta.npy ]]; then
    echo "== $(date '+%F %T') predict $run tta"
    .venv/bin/python scripts/predict.py --run $run --ckpt final --split validation --mode tta --save-probs 2>&1 | grep -v -i warning
  fi
done
echo "== $(date '+%F %T') all done"
