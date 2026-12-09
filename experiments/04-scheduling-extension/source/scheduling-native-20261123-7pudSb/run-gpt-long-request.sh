#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
out=gpt-c512-r64
mkdir "$out"
for k in 93411 93439; do
  echo "NATIVE $k $(date -Is)"
  rc=0
  /usr/bin/time -v -o "$out/native-$k.resources.txt" nice -n 15 "$py" \
    ../scheduling-scale-20261122-3B8ksf/frozen-kv.py --model gpt2_small --batch 16 --context 512 \
    --capacity 512 --tails 1 32 64 --seed "$k" --output "$out/native-$k.json" > "$out/native-$k.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/native-$k.exit"
  [ "$rc" -eq 0 ] || exit "$rc"
done
for k in 0 1; do
  echo "GRAPH $k $(date -Is)"
  rc=0
  /usr/bin/time -v -o "$out/case-$k.resources.txt" nice -n 15 "$py" \
     ./run-gpt-long-request.py --case "$k" --root "$out" > "$out/case-$k.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$out/case-$k.exit"
  [ "$rc" -eq 0 ] || exit "$rc"
done

