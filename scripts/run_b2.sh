#!/usr/bin/env bash
# Train the B2 (DeepLabV3+ R34) baseline and its single-change variants.
#
#   ./scripts/run_b2.sh                                  # every config in configs/b2/, seed 42
#   SEEDS="43 44" ./scripts/run_b2.sh configs/b2/b2_base.yaml configs/b2/b2_m1_samp.yaml
#
# Runs are named <config>_sd<seed>. Finished runs are skipped and an interrupted
# run resumes from weights/<run>/last.pt, so the script is safe to rerun.
# A failed run is reported and the next one starts.
# Compare: python scripts/compare_seeds.py b2_ --ref b2_base
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1

SEEDS="${SEEDS:-42}"
if [ $# -eq 0 ]; then set -- configs/b2/*.yaml; fi
mkdir -p outputs/logs

failed=()
for cfg in "$@"; do
  for seed in $SEEDS; do
    name="$(basename "$cfg" .yaml)_sd${seed}"
    if [ -f "outputs/$name/summary.json" ]; then
      echo "skip $name (done)"
      continue
    fi
    echo "=== $name ($(date '+%F %T'))"
    if ! python scripts/train.py --config "$cfg" --set "seed=$seed" --set "name=$name" \
        2>&1 | tee -a "outputs/logs/$name.log"; then
      echo "FAILED $name, see outputs/logs/$name.log"
      failed+=("$name")
    fi
  done
done

python scripts/compare_seeds.py b2_ --ref b2_base
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed runs: ${failed[*]}"
  exit 1
fi
