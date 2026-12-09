#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
wait_marker() {
  local marker=$1
  local process=$2
  until [ -s "$marker" ]; do
    local parent state
    parent=$(cat "$process")
    state=$(ps -o stat= -p "$parent" || :)
    if [ -z "$state" ] || [[ "$state" == Z* ]]; then
      printf '%s\n' "Job ended before recording $marker" >&2
      return 1
    fi
    sleep 20
  done
  [ "$(cat "$marker")" = 0 ]
}
case "$1" in
  graph)
    wait_marker gpt-b16-full.exit full-gpt.pid
    "$py" audit-graph.py gpt-b16-full > gpt-b16-full.audit.json
    ;;
  holdout)
    wait_marker native-gpt-holdout.exit native-gpt-holdout.pid
    "$py" admission.py --train native-gpt --test native-gpt-holdout --growth \
      --tokens 10 20 32 40 64 128 256 400 --output holdout-gpt.csv
    ;;
esac
