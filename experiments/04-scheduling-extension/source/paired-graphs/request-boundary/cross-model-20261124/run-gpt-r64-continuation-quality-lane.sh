#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
out=gpt-c512-r64-true-continuations
mkdir -p "$out"
exec 8>"$out/quality.lock"
flock -n 8
# Wait behind the more urgent native control if both would consume VM memory.
test -d llama-c1024-r200-whole-av
exec 9>llama-c1024-r200-whole-av/native.lock
echo "Waiting to share the native-control memory lane $(date -Is)"
flock -x 9
for i in 1 2; do
    while :; do
        mem=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
        if test "$mem" -ge 2180000; then break; fi
        sleep 45
    done
    disk=$(df -Pk . | awk 'NR==2 {print $4}')
    test "$disk" -ge 100000
    echo "QUALITY input=$i mem_kib=$mem $(date -Is)"
    rc=0
    /usr/bin/time -v -o "$out/input-$i.resources.txt" nice -n 18 "$py" -B \
        audit-gpt-r64-true-continuations.py --input "$i" --out "$out/input-$i" \
        > "$out/input-$i.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/input-$i.exit"
    test "$rc" = 0
done
