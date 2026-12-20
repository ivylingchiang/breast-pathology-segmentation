#!/bin/bash
# 2026-12-19 ablations of ens_w6, Validation only (Test is never touched). Cheapest first; each stage leaves
# ~/abl2/stageN.done. Runs are skipped once outputs/<run>/summary.json exists, predictions once their probs
# exist, so the script can be restarted.
#   1  re-predict (tta) the week-4 seeds whose probs were deleted on 12/19 (U42, U44, H42, H44: E1, E2, E4);
#      the 3 In situ models with overlapping 1024 px windows (slide: FP fix)          ~40 min
#   2  Phikon-v2 + UPerNet, near-baseline recipe (t1_pfm_r0) seeds 43, 44 + a rerun of 42 (PH)   ~1 h
#   3  E2: UNI2-h with a SegFormer MLP head / UPerNet without pyramid pooling, 3 seeds each      ~3 h
#   4  E1: DINOv2 ViT-g/14 (natural images) with the H-optimus-0 recipe, 3 seeds                ~3 h
#   5  SW: subtype loss (0.25, x2), (1, x2), (0.5, x1) at 1024 px, 3 seeds each                  ~9.5 h
# Usage: bash ~/abl2/run_abl2.sh [12345]
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
STAGES=${1:-12345}
log() { echo "== $(date '+%F %T') $*"; }
need_disk() {
  local free; free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
  if (( free < 40 )); then log "PAUSED: only ${free} GB free"; exit 2; fi
}
predict() {  # run mode
  [[ -f outputs/$1/probs_validation_$2.npy ]] && return 0
  log "predict $1 $2"
  .venv/bin/python scripts/predict.py --run "$1" --ckpt final --split validation --mode "$2" --save-probs 2>&1 | grep -v -i warning
  [[ -f outputs/$1/probs_validation_$2.npy ]] || { log "FAIL predict $1 $2"; return 1; }
}
train() {  # run
  need_disk
  [[ -f outputs/$1/summary.json ]] && return 0
  log "train $1"
  .venv/bin/python scripts/train.py --config ~/abl2/configs/$1.yaml 2>&1 | grep -v -i warning
  local rc=${PIPESTATUS[0]}
  (( rc == 0 )) || { log "FAIL train $1 (exit $rc)"; return 1; }
}
train_predict() {  # run: train, predict final.pt with tta, then drop best.pt (final.pt is the one used)
  train "$1" || return 1
  predict "$1" tta || return 1
  [[ -f weights/$1/final.pt && -f weights/$1/best.pt ]] && rm -f "weights/$1/best.pt"
  return 0
}
if [[ $STAGES == *1* ]]; then
  for r in w_uni2h_e6_lr5e-05_base_sd42 w_uni2h_e6_lr5e-05_base_sd44 w_hopt0_e6_lr5e-05_base_sd42 w_hopt0_e6_lr5e-05_base_sd44; do
    predict $r tta
  done
  for s in 42 43 44; do predict w6_uni2h_e6_lr5e-05_c1024_subtype0.5w2_sd$s slide; done
  touch ~/abl2/stage1.done; log "stage 1 done"
fi
if [[ $STAGES == *2* ]]; then
  for r in t1_pfm_r0_sd43 t1_pfm_r0_sd44 t1_pfm_r0_sd42_rerun; do train $r; done
  touch ~/abl2/stage2.done; log "stage 2 done"
fi
if [[ $STAGES == *3* ]]; then
  for s in 42 43 44; do
    for d in mlp noppm; do train_predict a2_uni2h_e6_lr5e-05_${d}_sd$s; done
  done
  touch ~/abl2/stage3.done; log "stage 3 done"
fi
if [[ $STAGES == *4* ]]; then
  for s in 42 43 44; do train_predict a1_dinov2g_e6_lr5e-05_base_sd$s; done
  touch ~/abl2/stage4.done; log "stage 4 done"
fi
if [[ $STAGES == *5* ]]; then
  for s in 42 43 44; do
    for w in 0.25w2 1w2 0.5w1; do train_predict w6_uni2h_e6_lr5e-05_c1024_subtype${w}_sd$s; done
  done
  touch ~/abl2/stage5.done; log "stage 5 done"
fi
log "all done"
