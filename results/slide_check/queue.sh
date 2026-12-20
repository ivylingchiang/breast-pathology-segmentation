#!/bin/bash
# Waits until the week-6 training queue (~/w6/run_train_w6.sh, another session's) has ended and the GPU
# has had no compute process for 3 checks in a row (2 min apart), then runs slide_check.py on Validation:
# a 2-ROI smoke test with pass/fail gates, the full prediction (~1 h), and the scoring. Test is never read.
# Writes only to ~/slide_check. Run inside tmux: tmux new -d -s slidechk 'bash ~/slide_check/queue.sh >> ~/slide_check/queue.log 2>&1'
cd ~/slide_check
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
PY=~/ML2026-Pathology-Segmentation/.venv/bin/python
echo "== $(date '+%F %T') waiting for the w6 queue to end and the GPU to be idle"
idle=0
while (( idle < 3 )); do
  sleep 120
  if pgrep -f run_train_w6.sh > /dev/null || [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
    idle=0
  else
    idle=$((idle + 1))
  fi
done
echo "== $(date '+%F %T') GPU idle; w6 log ends with: $(tail -1 ~/w6/run_train_w6.log)"
free=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
if (( free < 15 )); then echo "== $(date '+%F %T') STOPPED: only ${free} GB free (needs ~4 GB, keeps 10 spare)"; exit 2; fi
echo "== $(date '+%F %T') smoke test (2 ROIs)"
$PY slide_check.py predict --smoke > smoke.log 2>&1 || { echo "== $(date '+%F %T') FAILED smoke test, see smoke.log"; exit 1; }
grep -E "diff|SMOKE" smoke.log
echo "== $(date '+%F %T') predict (all Validation ROIs)"
$PY slide_check.py predict > predict.log 2>&1 || { echo "== $(date '+%F %T') FAILED predict, see predict.log"; exit 1; }
echo "== $(date '+%F %T') score"
$PY slide_check.py score > score.log 2>&1 || { echo "== $(date '+%F %T') FAILED score, see score.log"; exit 1; }
echo "== $(date '+%F %T') all done"
