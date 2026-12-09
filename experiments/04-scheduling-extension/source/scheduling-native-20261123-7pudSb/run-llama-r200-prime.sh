#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
test "$(cat llama-c1024-r200-endpoints.exit)" = 0
for attempt in $(seq 1 120); do
    if test -e llama-c1024-r200-graphs/seed-93611; then
        echo 'Primary R200 lane already started'
        exit 0
    fi
    mem=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
    if test -s gpt-progressive-prefix/graphs.exit && test "$mem" -ge 2380000; then
        break
    fi
    sleep 30
done
test -s gpt-progressive-prefix/graphs.exit
test "$mem" -ge 2380000
disk=$(df -Pk . | awk 'NR==2 {print $4}')
test "$disk" -ge 405000
echo "Priming the first Llama2 R200 layer with memory_kib=$mem $(date -Is)"
/usr/bin/time -v -o llama-r200-prime.resources.txt nice -n 17 "$py" -B prime-llama-r200-first-layer.py
