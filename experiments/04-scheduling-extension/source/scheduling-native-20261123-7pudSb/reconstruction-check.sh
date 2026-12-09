#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
/usr/bin/time -v -o reconstruction-check.resources.txt nice -n 10 \
 /home/lizr/software/venvs/research-base/bin/python ./reconstruct-gpt-checkpoint.py \
 --native gpt-native --out gpt-numerical-recovery > reconstruction-check.log 2>&1 || rc=$?
printf '%s\n' "$rc" > reconstruction-check.exit
exit "$rc"
