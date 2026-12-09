#!/usr/bin/env bash
# Run from any Ubuntu directory. Choose unused directory identifiers for each run.
set -euo pipefail
cd /home/lizr/projects/PAISE
root=results/scheduling-live-20261120
gem5=vendor/gem5-pim/build/X86/gem5.opt
py=/home/lizr/software/venvs/research-base/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

trace() {
    local id=$1 model=$2 batch=$3 context=$4 capacity=$5 steps=$6 cal=$7
    shift 7
    if [ -e "$root/$id" ] || [ -e "$root/$id.log" ]; then
        printf 'Choose a new run directory: %s\n' "$id" >&2
        return 2
    fi
    "$gem5" -d "$root/$id-gem5" "$root/attention.py" \
        --model "$model" --batch "$batch" --context "$context" --capacity "$capacity" \
        --steps "$steps" --cal-steps "$cal" --warmup --output "$root/$id" "$@" > "$root/$id.log" 2>&1
}

live() {
    local id=$1 arm=$2 threshold=$3 bias=$4 steps=$5 seed=$6
    if [ -e "$root/$id" ] || [ -e "$root/$id.log" ]; then
        printf 'Choose a new run directory: %s\n' "$id" >&2
        return 2
    fi
    "$gem5" -d "$root/$id-gem5" "$root/attention_live.py" --mode live \
        --calibration "$root/gpt2-b1-c128/calibration.csv" --arm "$arm" \
        --gpu-delay-target-ratio "$threshold" --bias "$bias" --seed "$seed" \
        --model gpt2_small --batch 1 --context 128 --capacity 128 --steps "$steps" \
        --cal-steps 4 --warmup --output "$root/$id" > "$root/$id.log" 2>&1
}

replay_run() {
    "$py" "$root/evaluate.py" "$root/$1" "$root/$2"
}
