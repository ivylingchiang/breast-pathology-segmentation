#!/usr/bin/env bash
# Start (or resume) the unattended runner inside tmux session "exp".
# Safe to call again: finished runs are skipped and unfinished ones resume.
#
#   DEADLINE="2026-12-11 12:00" ALLOW_ROI_CONTEXT=0 GPUS=0 ./scripts/run_all.sh
#   PLAN=w2 DEADLINE=... ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 2 (scripts/plan_w2.py)
#   PLAN=w3 DEADLINE=... ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh    # week 3 (scripts/plan_w3.py)
#   PLAN=w4 W4_MODELS=hibou,hopt0 DEADLINE=... ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
#                                                                     # week 4 (scripts/plan_w4.py)
#   PLAN=w5 W5_MODELS=conch,midnight DEADLINE=none ALLOW_ROI_CONTEXT=1 ./scripts/run_all.sh
#                                                                     # week 5 (scripts/plan_w5.py)
# DEADLINE=none: no deadline (runs are still stopped at their timeout, 2 x estimate + 15 min).
#
# Add to crontab so it restarts after a reboot:
#   @reboot cd /path/to/FinalProject && ./scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DEADLINE="${DEADLINE:-2026-12-11 12:00}"
ALLOW_ROI_CONTEXT="${ALLOW_ROI_CONTEXT:-0}"
PLAN="${PLAN:-w1}"
W4_MODELS="${W4_MODELS:-hibou,hopt0}"
W5_MODELS="${W5_MODELS:-conch,midnight,gigapath,hopt1}"
GPUS="${GPUS:-}"
mkdir -p outputs/logs

if tmux has-session -t exp 2>/dev/null; then
  echo "tmux session 'exp' is already running: tmux attach -t exp"
  exit 0
fi

GPU_ARG=""
[ -n "$GPUS" ] && GPU_ARG="--gpus $GPUS"
DEADLINE_ARG="--deadline '$DEADLINE'"
[ "$DEADLINE" = "none" ] && DEADLINE_ARG=""

tmux new-session -d -s exp "\
  source .venv/bin/activate && \
  export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=$ALLOW_ROI_CONTEXT PLAN=$PLAN W4_MODELS=$W4_MODELS W5_MODELS=$W5_MODELS && \
  python scripts/runner.py $DEADLINE_ARG $GPU_ARG 2>&1 | tee -a outputs/logs/runner.out; \
  echo 'runner exited'; sleep infinity"

# GPU usage every 10 minutes.
tmux new-window -d -t exp -n gpu "while true; do date >> outputs/logs/gpu.log; \
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader >> outputs/logs/gpu.log 2>&1; sleep 600; done"

echo "started: tmux attach -t exp   |   cat outputs/LEADERBOARD.md"
