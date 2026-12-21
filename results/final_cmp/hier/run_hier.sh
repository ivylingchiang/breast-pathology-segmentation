#!/bin/bash
# Kevin's three-level hierarchical loss on our In situ model (UNI2-h, 1024 px ROI crops), Validation only.
#   H1: loss.hier 0.25, all three terms (N10 setting)                3 seeds, ~60 min each
#   H2: loss.hier 0.25, In situ vs Invasive term only (K4 control)   3 seeds, ~60 min each
# Compared later (CPU) with the c1024 + subtype-loss runs of week 6 (the In situ source of ens_w6).
# Waits until the stain_w7 run (tmux stainw7) has ended and the GPU is idle; never runs next to another job.
# Each run: train (skipped once summary.json exists), then predict final.pt with tta and save probs.
# Usage: bash ~/hier/run_hier.sh [1|2|12]   (default 1)
cd ~/ML2026-Pathology-Segmentation
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
log() { echo "== $(date "+%F %T") $*"; }
wait_gpu() {
  local said=0
  while tmux has-session -t =stainw7 2>/dev/null || [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do
    (( said )) || { log "waiting for stain_w7 / a free GPU"; said=1; }
    sleep 300
  done
}
STAGES=${1:-1}
runs=()
[[ $STAGES == *1* ]] && runs+=(h1_uni2h_e6_lr5e-05_c1024_hier0.25_sd42 h1_uni2h_e6_lr5e-05_c1024_hier0.25_sd43 h1_uni2h_e6_lr5e-05_c1024_hier0.25_sd44)
[[ $STAGES == *2* ]] && runs+=(h2_uni2h_e6_lr5e-05_c1024_hierdcis0.25_sd42 h2_uni2h_e6_lr5e-05_c1024_hierdcis0.25_sd43 h2_uni2h_e6_lr5e-05_c1024_hierdcis0.25_sd44)
log "start: ${runs[*]}"
for run in "${runs[@]}"; do
  wait_gpu
  free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
  if (( free < 25 )); then log "PAUSED: only ${free} GB free"; exit 2; fi
  if [[ ! -f outputs/$run/summary.json ]]; then
    log "train $run"
    .venv/bin/python scripts/train.py --config ~/hier/configs/$run.yaml 2>&1 | grep -v -i warning
    rc=${PIPESTATUS[0]}
    if (( rc != 0 )); then log "FAIL train $run (exit $rc)"; continue; fi
  fi
  if [[ ! -f outputs/$run/probs_validation_tta.npy ]]; then
    log "predict $run tta"
    .venv/bin/python scripts/predict.py --run $run --ckpt final --split validation --mode tta --save-probs 2>&1 | grep -v -i warning
  fi
done
log "all done"
