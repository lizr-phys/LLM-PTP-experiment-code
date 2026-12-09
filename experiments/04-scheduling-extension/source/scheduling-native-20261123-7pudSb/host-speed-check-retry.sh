#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
repo=/home/lizr/projects/PAISE
this="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo/results/scheduling-scale-20261122-3B8ksf:$repo/src"
cmake -S "$repo" -B "$this/host-tuned-build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PAISE_STUDY_BACKEND=ON -DBUILD_UPSTREAM_KERNEL_TESTS=OFF \
    '-DCMAKE_CXX_FLAGS=-march=native -ffp-contract=off -include immintrin.h'
cmake --build "$this/host-tuned-build" --target paise_study -j1
python=/home/lizr/software/venvs/research-base/bin/python
for brand in original tuned; do
    if [ "$brand" = original ]; then lib="$repo/build/active-remap/libpaise_study.so"; else lib="$this/host-tuned-build/libpaise_study.so"; fi
    "$python" ./host-pim-speed.py "$lib" "host-pim-$brand.json"
done
"$python" - <<'PY'
import json
def load(brand):
    return json.load(open(f"host-pim-{brand}.json"))
baseline=load("original")
opt=load("tuned")
if baseline["receipt"]!=opt["receipt"]:
    raise ValueError("Compiler-tuned library changed modeled timing or output checks")
print(json.dumps(dict(status="passed",matched_simulated_receipt=True,
    host_cpu_ratio=baseline["host_cpu_seconds"]/opt["host_cpu_seconds"],
    host_wall_ratio=baseline["host_wall_seconds"]/opt["host_wall_seconds"],
    scope="one representative small shape; isolated compiler build"),indent=2))
PY
