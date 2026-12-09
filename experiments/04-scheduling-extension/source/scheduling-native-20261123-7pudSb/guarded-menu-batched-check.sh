#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
/usr/bin/time -v -o guarded-menu-batched.resources.txt nice -n 9 /home/lizr/software/venvs/research-base/bin/python ./evaluate-guarded-menu.py --out guarded-menu-batched > guarded-menu-batched.log 2>&1 || rc=$?
printf '%s\n' "$rc" > guarded-menu-batched.exit
exit "$rc"
