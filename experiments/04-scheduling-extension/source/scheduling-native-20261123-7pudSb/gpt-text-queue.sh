#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
while [ ! -f gpt-native.exit ]; do
    pid="$(cat gpt-native.pid)"
    cmd="$(ps -p "$pid" -o args= || true)"
    case "$cmd" in *run-gpt-native.py*) sleep 20;; *) printf 'Native GPT worker exited without receipt\n' >&2; break;; esac
done
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
printf 'TEXT PAIRED job start %s\n' "$(date -Is)"
/usr/bin/time -v -o gpt-text-pair.resources.txt nice -n 5 \
    /home/lizr/software/venvs/research-base/bin/python ./run-gpt-text.py \
    --input gpt-text/fixed-inputs.npy --output gpt-text-pair > gpt-text-pair.log 2>&1 || rc=$?
printf '%s\n' "$rc" > gpt-text-pair.exit
exit "$rc"
