#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
out=gpt-c512-r64
for k in 93411 93439; do
  test "$(cat "$out/native-$k.exit")" = 0
done
for k in 0 1; do
  for waiting in $(seq 1 60); do
    available=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
    if test "$available" -ge 1640000; then break; fi
    sleep 30
  done
  test "$available" -ge 1640000
  echo "GRAPH $k $(date -Is) available_kib=$available"
  rc=0
  /usr/bin/time -v -o "$out/case-$k.resources.txt" nice -n 17 "$py" \
     ./run-gpt-long-request.py --case "$k" --root "$out" > "$out/case-$k.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/case-$k.exit"
  [ "$rc" -eq 0 ] || exit "$rc"
done

