#!/usr/bin/env bash
# Run only within a new campaign directory. Reuse completed, validated samples after interruption.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
Z=$(dirname "$S")
T=$(cd "$Z/../.." && pwd)
J=$T/results/journal-opt-20261215
cd "$T"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
PY=/home/lizr/software/venvs/research-base/bin/python
record() {
    local tag=$1 rc=0
    shift
    if [ -e "$Z/logs/$tag.log" ];then echo "Refuse to overwrite $tag";return 2;fi
    "$@" >"$Z/logs/$tag.log" 2>&1 || rc=$?
    echo "$rc" >"$Z/logs/$tag.exit"
    sync -f "$Z"
    if [ "$rc" != 0 ];then tail -10 "$Z/logs/$tag.log";return "$rc";fi
}
case "$1" in
    native)
        record suite0 /usr/bin/time -v "$PY" -u -B "$S/idle.py" 0 2 &
        first=$!
        record suite1 /usr/bin/time -v "$PY" -u -B "$S/idle.py" 1 2 &
        second=$!
        wait "$first"
        wait "$second"
        record verify "$PY" -u -B "$S/verify_idle.py"
        record probes "$PY" -u -B "$S/probes.py"
        record share "$PY" -u -B "$S/share.py"
        record scenarios "$PY" -u -B "$S/scenarios.py"
        ;;
    sample)
        record traffic "$PY" -u -B "$S/traffic.py"
        record dla_prior "$PY" -u -B "$J/src/profiles.py" dla --model gpt2_small --samples 2 --seed 62024 --shape 2:896:1024 --output "$Z/results/dla-prior"
        record dla_hold "$PY" -u -B "$J/src/profiles.py" dla --model gpt2_small --samples 2 --seed 88731 --shape 2:896:1024 --output "$Z/results/dla-hold"
        ;;
    replay)
        record collect "$PY" -u -B "$S/collect.py"
        record model "$PY" -u -B "$S/tape.py"
        record sim "$PY" -u -B "$S/sim.py"
        record joint "$PY" -u -B "$S/joint.py"
        ;;
    *) exit 2 ;;
esac
