#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
while [ ! -s fast-host-large.exit ]; do
    cmd=$(ps -p "$(cat fast-host-validate.pid)" -o args= || true)
    case "$cmd" in *fast-host-validate.sh*) sleep 15;; *) exit 7;; esac
done
test "$(cat fast-host-large.exit)" = 0
while [ "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -lt 2100000 ]; do sleep 20; done
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/lizr/software/venvs/research-base/bin/python
rc=0
nice -n 10 "$py" ./compare-fast-b8.py > fast-host-b8-cross.log 2>&1 || rc=$?
printf '%s\n' "$rc" > fast-host-b8-cross.exit
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
while [ "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -lt 2300000 ]; do sleep 20; done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
rc=0
/usr/bin/time -v -o llama-fast-pair-b.resources.txt nice -n 9 "$py" ./run-llama-optimized.py \
    --output llama-fast-pair-b > llama-fast-pair-b.log 2>&1 || rc=$?
printf '%s\n' "$rc" > llama-fast-pair-b.exit
exit "$rc"
