#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
repo=/home/lizr/projects/PAISE
export PYTHONPATH="$repo/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/lizr/software/venvs/research-base/bin/python
runner="$repo/results/scheduling-scale-20261122-3B8ksf/native-profile.py"
while [ ! -s short-route.retry.exit ]; do
    ps -p "$(cat short-route.retry.pid)" -o args= | grep -q 'short-route-retry.sh' || break
    sleep 15
done
run_job() {
    local name="$1"
    shift
    printf 'ROUTINE %s %s\n' "$name" "$(date -Is)"
    local rc=0
    /usr/bin/time -v -o "$name.resources.txt" nice -n 9 \
      "$py" "$runner" "$@" --output "$name" > "$name.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$name.exit"
    return "$rc"
}
run_job routine-gpt-train --model gpt2_small --seed 62024 --shape 4:480:1024
run_job routine-gpt-test --model gpt2_small --seed 88291 --shape 4:480:512 --shape 4:480:1024
run_job routine-llama-train --model llama2_7b --seed 62024 --shape 2:256:512
run_job routine-llama-test --model llama2_7b --seed 88293 --shape 2:256:256 --shape 2:256:512
