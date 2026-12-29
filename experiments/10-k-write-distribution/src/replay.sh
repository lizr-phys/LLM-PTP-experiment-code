#!/bin/bash
set -euo pipefail
cd /home/lizr/projects/PAISE
here=$(cd "$(dirname "$0")" && pwd)
py=/home/lizr/software/venvs/research-base/bin/python
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C.UTF-8
out=$(mktemp -d "$PWD/results/kv-growth-repeat.XXXXXXXX")
echo "$out"
mkdir -p "$out"/{src,checks,results,analysis,logs}
cp "$here"/{jobs.txt,probe.py,verify.py,replay.sh} "$out/src/"
git rev-parse HEAD > "$out/checks/source-head.txt"
git status --porcelain --untracked-files=no > "$out/checks/baseline-status.txt"
while read -r tag model batch cap pos end seed; do
  cmd=("$py" -B "$out/src/probe.py" "$model" "$batch" "$cap" "$pos" "$end" "$seed")
  printf '%s ' "${cmd[@]}" > "$out/logs/$tag.command"
  rc=0
  /usr/bin/time -v -o "$out/logs/$tag.time" "${cmd[@]}" > "$out/logs/$tag.log" 2>&1 || rc=$?
  echo "$rc" > "$out/logs/$tag.exit"
  [ "$rc" = 0 ] || exit "$rc"
done < "$out/src/jobs.txt"
rc=0
"$py" -B "$out/src/verify.py" > "$out/logs/verify.log" 2>&1 || rc=$?
echo "$rc" > "$out/logs/verify.exit"
cat "$out/logs/verify.log"
exit "$rc"
