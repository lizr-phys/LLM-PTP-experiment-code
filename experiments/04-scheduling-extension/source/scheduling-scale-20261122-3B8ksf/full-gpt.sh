#!/usr/bin/env bash
set -euo pipefail
study=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$study"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cmd=(/home/lizr/software/venvs/research-base/bin/python "$study/full-gpt.py"
     --train "$study/native-gpt" --batch 16 --context 480 --budget 32 --tokens 32
     --seed 93017 --output "$study/gpt-b16-full")
printf '%q ' "${cmd[@]}" > gpt-b16-full.command.txt
printf '\n' >> gpt-b16-full.command.txt
rc=0
/usr/bin/time -v -o gpt-b16-full.resources.txt "${cmd[@]}" > gpt-b16-full.log 2>&1 || rc=$?
printf '%s\n' "$rc" > gpt-b16-full.exit
exit "$rc"
