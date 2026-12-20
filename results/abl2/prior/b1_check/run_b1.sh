#!/bin/bash
# b1's data-side changes on UNI2-h (week-4 D recipe = the ens_w4 UNI2-h recipe), Validation only.
# Test is never touched. 4 recipes x seeds 42-44 (configs in ~/b1_check/configs, made and checked by
# make_configs.py), ~25 min train + ~3 min tta predict each, about 6 h in all. Controls are the
# existing w_uni2h_e6_lr5e-05_base_sd42-44 runs (not retrained).
# Order = priority: hed, samp612, samp612+hed, geo.
# GPU: UNI2-h peaks at 24.6 GB of 32, so each step first waits until the GPU is free (3 checks).
# Disk: a run peaks at ~25 GB (last.pt plus its .tmp copy while saving); the queue pauses (exit 2)
# when fewer than MIN_FREE GB are free before a run. After a run its per-patch confusion matrices go
# to ~/b1_check/cms/<run>.npz, then its probs file and best.pt are deleted, so a finished run keeps
# final.pt (1.4 GB), metrics_validation_tta.json and the training logs. Probs can be remade from
# final.pt with predict.py (~3 min) if a recipe is worth ensembling.
# Usage: bash ~/b1_check/run_b1.sh   (safe to restart: finished steps are skipped)
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1
B=~/b1_check
PY=.venv/bin/python
MIN_FREE=27
log() { echo "== $(date '+%F %T') $*"; }
gpu_busy() {
  [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] && return 0
  (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) > 2000 ))
}
wait_gpu() {
  local idle=0 said=0
  while (( idle < 3 )); do
    if gpu_busy; then
      idle=0
      (( said )) || { log "GPU busy, waiting"; said=1; }
    else
      idle=$((idle + 1))
    fi
    (( idle < 3 )) && sleep 30
  done
}
for recipe in hed samp612 samp612+hed geo; do
  for seed in 42 43 44; do
    run=b1d_uni2h_e6_lr5e-05_${recipe}_sd${seed}
    [[ -f $B/cms/$run.npz ]] && continue
    if [[ ! -f outputs/$run/summary.json ]]; then
      free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
      if (( free < MIN_FREE )); then log "PAUSED: only ${free} GB free (need ${MIN_FREE}) before $run"; exit 2; fi
      wait_gpu
      log "train $run (${free} GB free)"
      $PY scripts/train.py --config $B/configs/$run.yaml 2>&1 | grep -v -i warning
      rc=${PIPESTATUS[0]}
      if (( rc != 0 )); then log "FAIL train $run (exit $rc)"; continue; fi
    fi
    if [[ ! -f outputs/$run/probs_validation_tta.npy ]]; then
      wait_gpu
      log "predict $run tta"
      $PY scripts/predict.py --run $run --ckpt final --split validation --mode tta --save-probs 2>&1 | grep -v -i warning
      rc=${PIPESTATUS[0]}
      if (( rc != 0 )); then log "FAIL predict $run (exit $rc)"; continue; fi
    fi
    log "extract $run"
    if $PY $B/compare_b1.py extract $run; then
      rm -f outputs/$run/probs_validation_tta.npy weights/$run/best.pt
    else
      log "FAIL extract $run (probs kept)"
    fi
  done
done
log "report"
$PY $B/compare_b1.py report
log "all done"
