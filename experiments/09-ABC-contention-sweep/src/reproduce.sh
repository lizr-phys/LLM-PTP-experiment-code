#!/usr/bin/env bash
# Default actions only check existing data. A full simulation always creates a new campaign.
set -euo pipefail
Z=$(realpath "$(dirname "$0")/..")
cd "$Z/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PY=/home/lizr/software/venvs/research-base/bin/python
case "$1" in
    verify) exec "$PY" -B "$Z/src/audit.py" --check ;;
    preflight|fresh) ;;
    *) echo 'Choose preflight, verify or fresh.';exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$(cat "$Z/checks/initial-head.txt")"
git status --porcelain --untracked-files=no | diff -u "$Z/checks/initial-status.txt" -
"$PY" -B - "$Z" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1]+'/src')
import audit,native
from design import *
plan=audit.check_sources()
for n in (0,16):
    for code in ARMS:
        m=js(folder(n,code)/'manifest.json')
        for f,digest in m['dependencies'].items():assert sha(T/f)==digest,f
assert native.LIB.is_file()
print('verified selection, runtime, previous sources and primary cohorts',plan['grid'])
PY
if [ "$1" = preflight ];then exit 0;fi
dir=$(mktemp -d "$PWD/results/abc-pressure-repeat.XXXXXXXX")
echo "New data in $dir"
mkdir "$dir"/{src,results,checks,logs,analysis}
cp "$Z"/src/*.{py,sh} "$dir/src/"
cp "$Z/checks/design.txt" "$dir/checks/"
git rev-parse HEAD > "$dir/checks/initial-head.txt"
git status --porcelain --untracked-files=no > "$dir/checks/initial-status.txt"
bash "$dir/src/run.sh" pilot
cmp "$Z/analysis/pilot.csv" "$dir/analysis/pilot.csv"
rc=0
bash "$dir/src/run.sh" native > "$dir/logs/launch.log" 2>&1 || rc=$?
echo "$rc" > "$dir/logs/launch.exit"
if [ "$rc" != 0 ];then tail -n 12 "$dir/logs/launch.log";exit "$rc";fi
for step in verify summarize audit;do bash "$dir/src/run.sh" "$step";done
"$PY" -B "$dir/src/audit.py" --check
sync -f "$dir"
