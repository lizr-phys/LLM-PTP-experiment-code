#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
/usr/bin/time -v -o short-route.resources.txt nice -n 9 /home/lizr/software/venvs/research-base/bin/python ./verify-short-route.py --output short-route-audit.json > short-route.log 2>&1 || rc=$?
printf '%s\n' "$rc" > short-route.exit
exit "$rc"
