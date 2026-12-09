#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
repo=/home/lizr/projects/PAISE
export PYTHONPATH="$repo/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=/home/lizr/software/venvs/research-base/bin/python
target="$repo/results/scheduling-scale-20261122-3B8ksf/frozen-kv.py"
for cap in 1024 1280; do
    arm="llama-prefix-holdout-k$cap"
    printf '%s begin %s\n' "$arm" "$(date -Is)"
    rc=0
    /usr/bin/time -v -o "$arm.resources.txt" nice -n 9 "$python" "$target" \
       --model llama2_7b --batch 8 --context 1024 --capacity "$cap" --tails 1 32 \
       --seed 88287 --output "$arm.json" > "$arm.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$arm.exit"
    if (( rc )); then exit "$rc"; fi
done
"$python" - <<'PY'
import json
from pathlib import Path
files=[Path(f"llama-prefix-holdout-k{x}.json") for x in (1024,1280)]
a,b=[json.loads(f.read_text()) for f in files]
keys=("model","seed","batch","initial_context","read_only_prefix","pim_checks")
if tuple(a[k] for k in keys)!=tuple(b[k] for k in keys) or a["pim_checks"]!=4:
    raise ValueError("Holdout runs did not match")
report=dict(seed=a["seed"], setup=[a["initialization_ticks"],b["initialization_ticks"]],contexts=[])
for light,wide in zip(a["rows"],b["rows"],strict=True):
    if light["context"]!=wide["context"]:
        raise ValueError("Holdout had different workloads")
    report["contexts"].append(dict(context=light["context"],
                                   ratio=wide["serial_split_ticks"]/light["serial_split_ticks"]))
with Path("llama-prefix-holdout-audit.json").open("x") as fp:
    json.dump(report,fp,indent=2)
    fp.write("\n")
print(json.dumps(report))
PY
