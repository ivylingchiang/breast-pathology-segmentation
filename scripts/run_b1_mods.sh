#!/usr/bin/env bash
# Issue #5, B1 part: train u0 and uc2 with seeds 42-44, predict Validation
# (best.pt, plain, PNG), and score uc2 against u0 with evaluate.py.
#
#   ./scripts/run_b1_mods.sh
#
# Configs: configs/b1_mods/. Safe to rerun: train.py skips a finished run
# (outputs/<run>/summary.json) and resumes an interrupted one from
# weights/<run>/last.pt; a finished prediction is skipped. A failed run is
# reported and the next one starts. Activate your Python environment first.
set -uo pipefail
cd "$(dirname "$0")/.."

RUNS="u0_sd42 u0_sd43 u0_sd44 uc2_sd42 uc2_sd43 uc2_sd44"
mkdir -p outputs/logs docs/tracks/b1_tables

failed=()
for r in $RUNS; do
  echo "=== $r train ($(date '+%F %T'))"
  if ! python scripts/train.py --config "configs/b1_mods/$r.yaml" 2>&1 | tee -a "outputs/logs/$r.log"; then
    echo "FAILED training $r, see outputs/logs/$r.log"
    failed+=("$r")
    continue
  fi
  if [ -f "outputs/$r/metrics_validation_plain.json" ] && [ -d "outputs/$r/pred_validation_plain" ]; then
    echo "skip $r predict (done)"
    continue
  fi
  echo "=== $r predict ($(date '+%F %T'))"
  if ! python scripts/predict.py --weights "weights/$r/best.pt" --split validation --mode plain --save-png \
      2>&1 | tee -a "outputs/logs/$r.log"; then
    echo "FAILED predicting $r, see outputs/logs/$r.log"
    failed+=("$r")
  fi
done

if [ ${#failed[@]} -gt 0 ]; then
  echo "failed runs: ${failed[*]}; evaluate.py not run. Fix them and rerun this script."
  exit 1
fi

echo "=== evaluate ($(date '+%F %T'))"
python scripts/evaluate.py \
    outputs/uc2_sd42/pred_validation_plain outputs/uc2_sd43/pred_validation_plain outputs/uc2_sd44/pred_validation_plain \
    --baseline outputs/u0_sd42/pred_validation_plain outputs/u0_sd43/pred_validation_plain outputs/u0_sd44/pred_validation_plain \
    --out docs/tracks/b1_tables/evaluation_validation.json \
    2>&1 | tee outputs/logs/b1_evaluate.log
echo "done ($(date '+%F %T')): docs/tracks/b1_tables/evaluation_validation.json"
