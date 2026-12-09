#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
while [ ! -s routine-llama-test.exit ]; do
    ps -p "$(cat routine-profile-queue.pid)" -o args= | grep -q 'routine-profile-queue.sh' || break
    sleep 15
done
for run in routine-gpt-train routine-gpt-test routine-llama-train routine-llama-test; do
    test "$(cat "$run.exit")" = 0
done
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rc=0
/usr/bin/time -v -o guarded-menu-routine.resources.txt nice -n 8 \
  /home/lizr/software/venvs/research-base/bin/python ./evaluate-guarded-menu.py --out guarded-menu-routine > guarded-menu-routine.log 2>&1 || rc=$?
printf '%s\n' "$rc" > guarded-menu-routine.exit
exit "$rc"
