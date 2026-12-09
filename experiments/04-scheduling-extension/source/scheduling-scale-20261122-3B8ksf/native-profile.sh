#!/usr/bin/env bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd)
label=$1
model=$2
seed=$3
shift 3
out=$study/$label
if [ -e "$out" ]; then
    printf 'Output already exists: %s\n' "$out" >&2
    exit 2
fi
cd /home/lizr/projects/PAISE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cmd=(/home/lizr/software/venvs/research-base/bin/python "$study/native-profile.py"
     --output "$out" --model "$model" --seed "$seed" "$@")
printf '%q ' "${cmd[@]}" > "$out.command.txt"
printf '\n' >> "$out.command.txt"
rc=0
/usr/bin/time -v -o "$out.resources.txt" "${cmd[@]}" > "$out.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$out.exit"
exit "$rc"
