#!/usr/bin/env bash
# From the existing Ubuntu PAISE checkout. Every fresh run uses a new directory.
set -euo pipefail
T=/home/lizr/projects/PAISE
cd "$T"
SRC=$(cd "$(dirname "$0")" && pwd)
PY=/home/lizr/software/venvs/research-base/bin/python
J=$T/results/journal-opt-20261215
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
case "${1:-help}" in
  verify) sha256sum -c "$SRC/../checks/profiler.sha256"; exec "$PY" -B "$SRC/verify.py" ;;
  fresh) ;;
  *) echo 'Usage: bash src/reproduce.sh verify | fresh';exit 2;;
esac
Q=$(mktemp -d "$T/results/abc-joint-repeat.XXXXXXXX")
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
sha256sum "$J/src/profiles.py" "$J/src/shared.py" results/scheduling-scale-20261122-3B8ksf/native-profile.py > "$Q/checks/profiler.sha256"
record d1 "$PY" -B "$Q/src/dla.py" 4:896 5:896 6:832 5:768
record d2 "$PY" -B "$Q/src/dla.py" 4:832 5:832 6:768 7:832
record pack0 "$PY" -B "$Q/src/pack.py" 4:896 4:832 3:768
record a1 "$PY" -B "$Q/src/scan.py" 4:896 4:832 5:896 5:832
record ref4 "$PY" -B -u "$Q/src/reference.py" 4 896 32 88731
record dla973 "$PY" -B -u "$Q/src/dla.py" 4:896:62024:973
record atu973 "$PY" -B -u "$Q/src/scan.py" 4:896:62024:973
record pack973 "$PY" -B -u "$Q/src/pack.py" 4:896:973
record more1 "$PY" -B -u "$Q/src/dla.py" 4:896:62024:974 4:896:62024:976 4:896:62024:978
record more2 "$PY" -B -u "$Q/src/dla.py" 4:896:62024:975 4:896:62024:972 4:896:62024:971
record pack975 "$PY" -B -u "$Q/src/pack.py" 4:896:975
record atu975 "$PY" -B -u "$Q/src/scan.py" 4:896:62024:975
"$PY" -B "$Q/src/selection.py"
date -Is > "$Q/checks/locked-at.txt"
# Masters use the same planning input. Each forks two children at a time.
record suite0 /usr/bin/time -v "$PY" -u -B "$Q/src/trial.py" 0 2 &
first=$!
record suite1 /usr/bin/time -v "$PY" -u -B "$Q/src/trial.py" 1 2 &
second=$!
record packnear "$PY" -B -u "$Q/src/pack.py" 4:896:974 4:896:976
record hold "$PY" -B -u "$J/src/profiles.py" dla --model gpt2_small --samples 8 --seed 42029 --shape 4:896:975 --output "$Q/results/hold975"
"$PY" -B "$Q/src/selection.py"
wait "$first"
wait "$second"
record verify "$PY" -B -u "$Q/src/verify.py"
cat "$Q/logs/verify.log"
