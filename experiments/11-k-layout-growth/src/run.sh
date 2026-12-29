#!/bin/bash
set -euo pipefail
cd /home/lizr/projects/PAISE
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LC_ALL=C.UTF-8
py=/home/lizr/software/venvs/research-base/bin/python
out=$(cd "$(dirname "$0")/.." && pwd)
tag=$1
set -- $(awk -v t="$tag" '$1==t{print}' "$out/src/jobs.txt")
test $# = 7
test ! -e "$out/logs/$tag.command"
cmd=("$py" -B "$out/src/measure.py" "$@")
printf '%q ' "${cmd[@]}" > "$out/logs/$tag.command"
rc=0
/usr/bin/time -v -o "$out/logs/$tag.time" "${cmd[@]}" > "$out/logs/$tag.log" 2>&1 || rc=$?
echo "$rc" > "$out/logs/$tag.exit"
tail -8 "$out/logs/$tag.log"
exit "$rc"
