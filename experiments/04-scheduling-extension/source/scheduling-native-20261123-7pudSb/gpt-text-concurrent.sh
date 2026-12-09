#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
printf 'TEXT PAIRED job started with MemAvailable=%s kB at %s\n' \
    "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" "$(date -Is)"
/usr/bin/time -v -o gpt-text-pair.resources.txt nice -n 5 \
    /home/lizr/software/venvs/research-base/bin/python ./run-gpt-text.py \
    --input gpt-text/fixed-inputs.npy --output gpt-text-pair > gpt-text-pair.log 2>&1 || rc=$?
printf '%s\n' "$rc" > gpt-text-pair.exit
exit "$rc"
