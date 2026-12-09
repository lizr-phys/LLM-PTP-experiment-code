#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")"
repo=/home/lizr/projects/PAISE
previous="$repo/results/scheduling-scale-20261122-3B8ksf"
python=/home/lizr/software/venvs/research-base/bin/python
export PYTHONPATH="$repo/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
/usr/bin/time -v -o llama-prefix-1024.resources.txt nice -n 9 \
    "$python" "$previous/frozen-kv.py" --model llama2_7b --batch 8 \
    --context 1024 --capacity 1024 --tails 1 32 100 --seed 77314 \
    --output llama-prefix-1024.json > llama-prefix-1024.log 2>&1 || rc=$?
printf '%s\n' "$rc" > llama-prefix-1024.exit
exit "$rc"
