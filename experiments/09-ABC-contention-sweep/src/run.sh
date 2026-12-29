#!/usr/bin/env bash
set -euo pipefail
Z=$(cd "$(dirname "$0")/.." && pwd)
T=$(realpath "$Z/../..")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T/src"
PY=/home/lizr/software/venvs/research-base/bin/python
cd "$T"
record(){
    local tag=$1 rc=0
    shift
    test ! -e "$Z/logs/$tag.log" || { echo "Refusing to overwrite $tag";return 2; }
    "$@" > "$Z/logs/$tag.log" 2>&1 || rc=$?
    echo "$rc" > "$Z/logs/$tag.exit"
    sync -f "$Z"
    if [[ $rc != 0 ]];then tail -n 8 "$Z/logs/$tag.log";return "$rc";fi
}
case "$1" in
    pilot) record pilot "$PY" -u -B "$Z/src/pilot.py" ;;
    native)
        test "$(cat "$Z/logs/pilot.exit")" = 0
        record suite0 /usr/bin/time -v "$PY" -u -B "$Z/src/native.py" 0 1 &
        first=$!
        record suite1 /usr/bin/time -v "$PY" -u -B "$Z/src/native.py" 1 3 &
        second=$!
        wait "$first";wait "$second" ;;
    verify|summarize|audit) record "$1" "$PY" -u -B "$Z/src/$1.py" ;;
    *) exit 2 ;;
esac
