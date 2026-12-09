#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
for n in 1 2; do
    available=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
    test "$available" -ge 1740000
    echo "Stage graph n=$n available_kib=$available $(date -Is)"
    rc=0
    /usr/bin/time -v -o "gpt-progressive-prefix/input-$n.resources.txt" nice -n 17 "$py" -B run-gpt-progressive-graph.py --input "$n" > "gpt-progressive-prefix/input-$n.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "gpt-progressive-prefix/input-$n.exit"
    test "$rc" = 0
done
