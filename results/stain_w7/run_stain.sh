#!/bin/bash
# Wide stain augmentation on the ens_w6 base members, Validation only (Test is never read).
# Waits until the slide_ens inference (tmux slideens) has ended and the GPU is idle, then trains and predicts
# (tta, probs saved) in this order: UNI2-h sd43, H-optimus-0 sd43, UNI2-h sd42, sd44; then re-predicts the base
# UNI2-h sd42/sd44 controls (their probs were deleted on 12/19; final.pt is kept); then scores on CPU.
# Configs: ~/stain_w7/configs (made and checked by make_configs.py). Safe to restart: finished steps are skipped.
# Disk: a 1.1B run peaks at ~37 GB; the queue pauses (exit 2) when fewer than MIN_FREE GB are free before a run.
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1
W=~/stain_w7
PY=.venv/bin/python
MIN_FREE=45
log() { echo "== $(date '+%F %T') $*"; }
gpu_busy() {
  [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] && return 0
  (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) > 2000 ))
}
wait_gpu() {
  local idle=0 said=0
  while (( idle < 3 )); do
    if tmux has-session -t slideens 2>/dev/null || gpu_busy; then
      idle=0
      (( said )) || { log "waiting for slide_ens / a free GPU"; said=1; }
    else
      idle=$((idle + 1))
    fi
    (( idle < 3 )) && sleep 30
  done
}
predict() {
  local run=$1
  [[ -f outputs/$run/probs_validation_tta.npy ]] && return 0
  wait_gpu
  log "predict $run tta"
  $PY scripts/predict.py --run $run --ckpt final --split validation --mode tta --save-probs 2>&1 | grep -v -i warning
  local rc=${PIPESTATUS[0]}
  (( rc == 0 )) || log "FAIL predict $run (exit $rc)"
  return $rc
}
log "start"
for run in w7_uni2h_e6_lr5e-05_stainw_sd43 w7_hopt0_e6_lr5e-05_stainw_sd43 w7_uni2h_e6_lr5e-05_stainw_sd42 w7_uni2h_e6_lr5e-05_stainw_sd44; do
  if [[ ! -f weights/$run/final.pt ]]; then
    wait_gpu
    free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
    if (( free < MIN_FREE )); then log "PAUSED: only ${free} GB free (need ${MIN_FREE}) before $run"; exit 2; fi
    log "train $run (${free} GB free)"
    $PY scripts/train.py --config $W/configs/$run.yaml 2>&1 | grep -v -i warning
    rc=${PIPESTATUS[0]}
    if (( rc != 0 )); then log "FAIL train $run (exit $rc)"; continue; fi
  fi
  predict $run
done
for run in w_uni2h_e6_lr5e-05_base_sd42 w_uni2h_e6_lr5e-05_base_sd44; do predict $run; done
log "score"
$PY $W/score_stain.py
log "all done (exit $?)"
