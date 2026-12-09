#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
until [ -s native-llama-holdout.exit ]; do
  parent=$(cat native-llama-holdout.pid)
  state=$(ps -o stat= -p "$parent" || :)
  if [ -z "$state" ] || [[ "$state" == Z* ]]; then
    printf 'Holdout stopped before the exit marker\n' >&2
    exit 2
  fi
  sleep 20
done
[ "$(cat native-llama-holdout.exit)" = 0 ]
"$py" ablate-scale.py --train native-llama --test native-llama-holdout --output ablation-llama-holdout.csv
"$py" choose-dual-prefix.py --train native-llama --test native-llama-holdout --output dual-prefix-llama-holdout.csv
rc=0
/usr/bin/time -v -o frozen-kv-llama-large.resources.txt \
  "$py" frozen-kv.py --model llama2_7b --batch 8 --context 1024 --capacity 1280 --tails 1 32 100 \
  --seed 77314 --output frozen-kv-b8-c1024.json > frozen-kv-llama-large.log 2>&1 || rc=$?
printf '%s\n' "$rc" > frozen-kv-llama-large.exit
exit "$rc"
