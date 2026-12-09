#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
test "$(cat llama-c1024-r200-endpoints.exit)" = 0
mkdir -p llama-c1024-r200-whole-av
exec 9>llama-c1024-r200-whole-av/native.lock
flock -n 9
for seed in 93483 93503; do
    for c in 1024 1123 1223; do
        state="llama-c1024-r200-whole-av/seed-$seed-context-$c"
        test ! -s "$state.json" || continue
        while :; do
            mem=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
            if test "$mem" -ge 2400000; then break; fi
            sleep 45
        done
        echo "MEASURING WHOLE AV seed=$seed context=$c memory_kib=$mem $(date -Is)"
        rc=0
        /usr/bin/time -v -o "$state.resources.txt" nice -n 18 "$py" -B \
            probe-llama-r200-whole-av.py --seed "$seed" --context "$c" >"$state.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" >"$state.exit"
        test "$rc" = 0
    done
done
