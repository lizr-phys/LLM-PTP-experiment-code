#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/lizr/software/venvs/research-base/bin/python
model_dir=../scheduling-scale-20261122-3B8ksf
test -f "$model_dir/native-gpt/b16-c512-k512/summary.json"
out=gpt-c512-heldout
mkdir "$out"
case_count=0

run_case() {
    local label="$1"
    shift
    local rc=0
    echo "BEGIN $label $(date -Is)"
    /usr/bin/time -v -o "$out/$label.resources.txt" nice -n 15 "$py" "$@" > "$out/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/$label.exit"
    [ "$rc" -eq 0 ] || exit "$rc"
    case_count=$((case_count+1))
}

run_case train-wide "$model_dir/native-profile.py" --model gpt2_small --shape 16:512:1024 \
    --seed 62024 --output "$out/wide-train"
run_case heldout-layouts "$model_dir/native-profile.py" --model gpt2_small --shape 16:512:512 \
    --shape 16:512:1024 --seed 93033 --output "$out/wide-and-compact-heldout"
run_case heldout-frozen "$model_dir/frozen-kv.py" --model gpt2_small --batch 16 --context 512 \
    --capacity 512 --tails 1 32 --seed 93039 --output "$out/frozen-endpoints.json"
run_case audit ./audit-gpt-c512-heldout.py
printf '%s steps passed\n' "$case_count"

