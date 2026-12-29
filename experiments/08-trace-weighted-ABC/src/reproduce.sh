#!/usr/bin/env bash
# Work in a distinct campaign under the same checkout. No package installs or source changes.
set -euo pipefail
old=$(cd "$(dirname "$0")/.." && pwd)
T=$(cd "$old/../.." && pwd)
cd "$T"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
PY=/home/lizr/software/venvs/research-base/bin/python
if [[ $# != 1 ]];then echo 'Specify preflight, verify, or fresh.';exit 2;fi
case "$1" in
    verify)
        "$PY" -B "$old/src/audit.py" --readonly
        exit ;;
    fresh|preflight) ;;
    *) exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$(cat "$old/checks/initial-head.txt")"
git status --porcelain --untracked-files=no | diff -u "$old/checks/initial-status.txt" -
"$PY" -B "$old/src/receive.py"
for f in journal-opt-20261215/src/horizontal.py b-boundary-20261215/src/selection.py abc-joint-20261215/src/selection.py;do
    test -r "$T/results/$f"
done
"$PY" -B - "$old" <<'PY'
import sys,hashlib,json
from pathlib import Path
old=Path(sys.argv[1])
for key,expected in json.loads((old/'checks/timing-sources.json').read_text()).items():
    p=Path(key)
    if p.is_relative_to(old.relative_to(Path.cwd())):continue
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected,key
print("Shared timing inputs verified")
PY
if [[ $1 = preflight ]];then exit;fi
Z=$(mktemp -d "$T/results/trace-abc-repeat.XXXXXXXX")
printf 'Campaign %s\n' "$Z"
mkdir "$Z"/{analysis,checks,results,src,logs}
cp "$old"/src/*.{py,sh} "$Z/src/"
cp "$old"/checks/{analysis-plan,trace-design,gpt2-contribution-plan,control,pair,dla-pair,queue-control}.txt "$Z/checks/"
git rev-parse HEAD > "$Z/checks/initial-head.txt"
git status --porcelain --untracked-files=no > "$Z/checks/initial-status.txt"
job() {
    local tag="$1" rc=0
    "$PY" -B -u "$Z/src/$tag.py" >"$Z/logs/$tag.log" 2>&1 || rc=$?
    echo "$rc" >"$Z/logs/$tag.exit"
    if [[ $rc != 0 ]];then tail -n 12 "$Z/logs/$tag.log";exit "$rc";fi
}
bash "$Z/src/jobs.sh" sample
bash "$Z/src/jobs.sh" replay
job blocks
job bounds
job queue_load
job pair
job pair_dla
job verify_pair
job hybrid
bash "$Z/src/jobs.sh" native
job overview
job audit
"$PY" -B "$Z/src/audit.py" --readonly
sync -f "$Z"
