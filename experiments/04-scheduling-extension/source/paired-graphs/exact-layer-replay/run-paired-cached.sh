#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
exec 9>paired-replay-output.lock
flock -n 9
for seed in 88201 88219; do
    arm="full-seed-$seed"
    if [ -s "$arm/comparison.json" ]; then
        continue
    fi
    stamp="$(date +%Y%m%d-%H%M%S).cached"
    rc=0
    /usr/bin/time -v -o "$arm.$stamp.resources.txt" nice -n 6 "$py" ./resume-llama-cached.py \
      --seed "$seed" --output "$arm" --stamp "$stamp" > "$arm.$stamp.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$arm.$stamp.exit"
    if [ "$rc" -ne 0 ]; then
        exit "$rc"
    fi
done

