#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
while [ ! -s fast-host-build.exit ]; do
    build_cmd=$(ps -p "$(cat fast-host-build.pid)" -o args= || true)
    case "$build_cmd" in *fast-host-build.sh*) sleep 10;; *) exit 7;; esac
done
test "$(cat fast-host-build.exit)" = 0
export PYTHONPATH=/home/lizr/projects/PAISE/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/lizr/software/venvs/research-base/bin/python
small=0
nice -n 10 "$py" ./compare-fast-host.py small --output fast-host-small > fast-host-small.log 2>&1 || small=$?
printf '%s\n' "$small" > fast-host-small.exit
if [ "$small" -ne 0 ]; then exit "$small"; fi
while [ "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)" -lt 2100000 ]; do sleep 20; done
big=0
nice -n 10 "$py" ./compare-fast-host.py large --output fast-host-large > fast-host-large.log 2>&1 || big=$?
printf '%s\n' "$big" > fast-host-large.exit
exit "$big"
