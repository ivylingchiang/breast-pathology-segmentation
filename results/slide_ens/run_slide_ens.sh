#!/bin/bash
# Validation only: smoke test, then predict the 5 ens_w6 members with slide512 / slide512ms, then score on CPU.
cd ~/ML2026-Pathology-Segmentation || exit 1
export HF_HUB_OFFLINE=1 ALLOW_ROI_CONTEXT=1
PY=.venv/bin/python
S=~/slide_ens/slide_ens.py
echo "== $(date '+%F %T') smoke"
$PY $S predict --smoke 2>&1 | grep -v -i warning || true
if ! $PY -c "import json,sys; c=json.load(open('$HOME/slide_ens/smoke.json')); sys.exit(0 if all(v['ok'] for v in c.values()) and len(c)==5 else 1)"; then
  echo "== SMOKE FAILED"; exit 1
fi
echo "== $(date '+%F %T') predict"
$PY $S predict 2>&1 | grep -v -i warning
echo "== $(date '+%F %T') score"
$PY $S score
echo "== $(date '+%F %T') all done (exit $?)"
