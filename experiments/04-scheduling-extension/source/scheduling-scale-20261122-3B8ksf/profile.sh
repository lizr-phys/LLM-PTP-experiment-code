#!/usr/bin/env bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd)
model=$1
shift
folder=$study/$model-screen
if [ -e "$folder" ]; then
    printf 'Output already exists: %s\n' "$folder" >&2
    exit 2
fi
cd /home/lizr/projects/PAISE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cmd=("$PWD/vendor/gem5-pim/build/X86/gem5.opt" -d "$folder-gem5" "$study/probe-shapes.py"
     --model "$model" --hardware "$PWD/configs/hardware/gpu_trace_iccd_1000.json"
     --seed 62023 --output "$folder" "$@")
printf '%q ' "${cmd[@]}" > "$folder.command.txt"
printf '\n' >> "$folder.command.txt"
rc=0
/usr/bin/time -v -o "$folder.resources.txt" "${cmd[@]}" > "$folder.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$folder.exit"
exit "$rc"
