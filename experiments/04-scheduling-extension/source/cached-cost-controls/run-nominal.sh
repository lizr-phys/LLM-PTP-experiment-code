#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
cd /home/lizr/projects/PAISE
out="$1"
case "$2" in
    distance7) ratio=.93; bias=.10; horizon=24; seed=5719 ;;
    near)      ratio=.97; bias=.05; horizon=4;  seed=1729 ;;
    *) exit 2 ;;
esac
base=results/scheduling-live-20261120
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
code=0
vendor/gem5-pim/build/X86/gem5.opt -d "$out/$2-gem5" "$base/attention_live.py" \
    --mode live --model gpt2_small --batch 1 --context 128 --capacity 128 \
    --steps "$horizon" --cal-steps 4 --seed "$seed" --warmup \
    --calibration "$base/gpt2-b1-c128/calibration.csv" \
    --arm static_prior --gpu-delay-target-ratio "$ratio" --bias "$bias" \
    --output "$out/$2" > "$out/$2.log" 2>&1 || code=$?
printf '%s\n' "$code" > "$out/$2.exit"
exit "$code"
