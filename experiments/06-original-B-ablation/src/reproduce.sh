#!/usr/bin/env bash
# From the existing Ubuntu PAISE checkout. Every fresh run uses a new directory.
set -euo pipefail
T=/home/lizr/projects/PAISE
cd "$T"
SRC=$(cd "$(dirname "$0")" && pwd)
PY=/home/lizr/software/venvs/research-base/bin/python
J=$T/results/journal-opt-20261215
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
case "$1" in
  verify) exec "$PY" -B "$SRC/verify.py" ;;
  fresh) ;;
  *) echo 'Usage: bash src/reproduce.sh verify | fresh';exit 2;;
esac
Q=$(mktemp -d "$T/results/b-boundary-repeat.XXXXXXXX")
echo "$Q"
mkdir "$Q"/{checks,src,analysis,results,logs}
cp "$SRC/"*.py "$SRC/reproduce.sh" "$Q/src/"
cp "$SRC/../checks/protocol.txt" "$Q/checks/"
git rev-parse HEAD > "$Q/checks/initial-head.txt"
git status --porcelain --untracked-files=no > "$Q/checks/initial-status.txt"
record() {
    local tag=$1 rc=0
    shift
    "$@" > "$Q/logs/$tag.log" 2>&1 || rc=$?
    echo "$rc" > "$Q/logs/$tag.exit"
    if [[ $rc != 0 ]];then tail -12 "$Q/logs/$tag.log";return "$rc";fi
}
# Original commands by group. Serial order outside batches limits peak RAM.
record lower "$PY" -B "$Q/src/scan.py" 4:640 4:592 4:576 4:624 4:560
record short "$PY" -B "$Q/src/scan.py" 2:768 2:896 2:960 2:640 3:640
record upper "$PY" -B "$Q/src/scan.py" 4:960 4:992 4:1000 3:960 3:992
record low2 "$PY" -B "$Q/src/scan.py" 2:952 2:944 2:912 2:928 2:880 2:864 2:848 2:832
record low3 "$PY" -B "$Q/src/scan.py" 3:768 3:832 3:896 3:928 4:552 4:544
record edges "$PY" -B "$Q/src/scan.py" 2:948 2:950 2:946 2:949 2:951 2:947 2:945 2:894 2:892
record pack0 "$PY" -B "$Q/src/pack.py" 2:960 2:896 3:640 4:576
record pack1 "$PY" -B "$Q/src/pack.py" 2:952 2:944 2:912
record exactnear "$PY" -B "$Q/src/pack.py" 2:946 2:948 2:945 2:947 2:894 2:892
record exact2 "$PY" -B "$Q/src/pack.py" 2:950 2:949 2:951
"$PY" -B "$Q/src/selection.py"
date -Is > "$Q/checks/locked-at.txt"
record gpu950 "$PY" -B -u "$Q/src/reference.py" 2 950 64 88731
record gpu946 "$PY" -B -u "$Q/src/reference.py" 2 946 32 88731
record suite946 /usr/bin/time -v "$PY" -u -B "$Q/src/trial.py" 946 suite 2
record suite950 /usr/bin/time -v "$PY" -u -B "$Q/src/trial.py" 950 suite 3
for c in 946 950;do
    record hold$c "$PY" -B "$J/src/profiles.py" atu_forward --model gpt2_small --samples 8 --seed 42029 --shape "2:$c:1024" --output "$Q/results/hold$c"
done
record verify "$PY" -B -u "$Q/src/verify.py"
cat "$Q/logs/verify.log"
