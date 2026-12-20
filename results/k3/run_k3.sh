#!/bin/bash
# Wait for the member download, then K3 check and run (Validation only, CPU).
cd ~/ML2026-Pathology-Segmentation || exit 1
until grep -q '== download done' ~/k123/members/download.log; do sleep 10; done
if grep -q '^FAIL' ~/k123/members/download.log; then echo "== download FAIL"; exit 1; fi
.venv/bin/python ~/k123/k3.py check || { echo "== check exit $?"; exit 1; }
.venv/bin/python ~/k123/k3.py run
echo "== run exit $?"
