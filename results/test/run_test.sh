#!/usr/bin/env bash
# Test run of 2026-12-16 (docs/evaluation.md Sections 5.5 and 6): each step once, stop at the first failure.
# Runs inside tmux session test1216 on the 5090. Log: ~/test_1216/run.log
set -uo pipefail
REPO=~/ML2026-Pathology-Segmentation
LOG=~/test_1216/run.log
PY=$REPO/.venv/bin/python
export HF_HUB_OFFLINE=1
mkdir -p ~/test_1216
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() {  # step <name> <dir> <cmd...>
  local name=$1 dir=$2; shift 2
  say "START $name: $*"
  (cd "$dir" && "$@") >> ~/test_1216/"$name".out 2>&1
  local code=$?
  if [ $code -ne 0 ]; then say "FAILED $name exit $code (see ~/test_1216/$name.out)"; exit $code; fi
  say "DONE $name"
}

say "test run start; final = $(tr -d ' \n' < $REPO/outputs/final/ensemble.json | grep -o '"run":"[^"]*"' | tr '\n' ' ')"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG"

# 0. Synthetic sanity checks of the metric code (no data).
step check_metrics ~/eval_tmp $PY scripts/check_metrics.py
# 1. Final model on Test.
step final_test $REPO env ALLOW_ROI_CONTEXT=1 $PY scripts/ensemble.py apply \
  --ensemble outputs/final/ensemble.json --split test --final
# 2. Control, 3 seeds, plain.
for s in 42 43 44; do
  step control_sd$s $REPO $PY scripts/predict.py --run t1_sf2_r0_sd$s --split test --mode plain --final --save-png
done
# 3. Full panel and the paired comparison -> outputs/evaluation_test.json
step evaluate ~/eval_tmp $PY scripts/evaluate.py outputs/final --split test --final \
  --baseline outputs/t1_sf2_r0_sd42/pred_test_plain outputs/t1_sf2_r0_sd43/pred_test_plain \
             outputs/t1_sf2_r0_sd44/pred_test_plain
say "ALL DONE"
