#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
repo=/home/lizr/projects/PAISE
python=/home/lizr/software/venvs/research-base/bin/python
export PYTHONPATH="$repo/src"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
run_one() {
    local name="$1"
    shift
    if [ -s "$name/comparison.json" ] && [ -f "$name.exit" ] && [ "$(cat "$name.exit")" = 0 ]; then
        printf '%s verified receipt already present\n' "$name"
        return 0
    fi
    local log="$name.log" resources="$name.resources.txt"
    if [ -e "$log" ]; then
        local suffix
        suffix="$(date +%Y%m%d-%H%M%S)"
        log="$name.resume.$suffix.log"
        resources="$name.resume.$suffix.resources.txt"
    fi
    if [ -e "$name.command.txt" ]; then
        printf '%s resuming at %s\n' "$name" "$(date -Is)"
    else
        printf '%q ' "$python" run-llama-layered.py --output "$name" "$@" > "$name.command.txt"
        printf '\n' >> "$name.command.txt"
    fi
    printf '%s running at %s\n' "$name" "$(date -Is)"
    local rc=0
    /usr/bin/time -v -o "$resources" nice -n 5 \
        "$python" run-llama-layered.py --output "$name" "$@" > "$log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$name.exit"
    return "$rc"
}
run_one llama-smoke --layers 1 --steps 2 --chunk 64 --seed 88201
run_one llama-all32-pair-a --layers 32 --steps 32 --chunk 64 --seed 88201
run_one llama-all32-pair-b --layers 32 --steps 32 --chunk 64 --seed 88219
