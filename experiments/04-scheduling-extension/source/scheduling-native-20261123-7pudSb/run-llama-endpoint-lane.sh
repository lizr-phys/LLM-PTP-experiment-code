#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
gpt=$(cat gpt-c512-r64.pid)
until [ -s gpt-c512-r64.exit ]; do
    if ! ps -p "$gpt" -o args= | grep -q 'run-gpt-long-request.sh'; then
        echo "GPT diagnostic lane no longer owns its recorded process"
        break
    fi
    sleep 30
done
printf 'Beginning Llama native endpoints at %s\n' "$(date -Is)"
/usr/bin/time -v -o llama-c1024-r200-endpoints.resources.txt nice -n 15 "$py" ./run-llama-hybrid-endpoints.py

