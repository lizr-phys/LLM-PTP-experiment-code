#!/bin/bash
set -euo pipefail
cd /home/lizr/projects/PAISE
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LC_ALL=C.UTF-8
py=/home/lizr/software/venvs/research-base/bin/python
src=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d "$PWD/results/kv-balance-replay.XXXXXXXX")
echo "$out"
mkdir -p "$out"/{checks,src,analysis,results,logs}
cp "$src"/{plan.txt,measure.py,verify.py,probe.py,run.sh,jobs.txt,replay.sh} "$out/src/"
git rev-parse HEAD > "$out/checks/head.txt"
git status --porcelain --untracked-files=no > "$out/checks/initial-status.txt"
date --iso-8601=seconds > "$out/checks/start.txt"
while read -r tag rest; do
    bash "$out/src/run.sh" "$tag"
done < "$out/src/jobs.txt"
"$py" -B "$out/src/verify.py" | tee "$out/logs/verify.log"
date --iso-8601=seconds > "$out/checks/end.txt"
git status --porcelain --untracked-files=no > "$out/checks/final-status.txt"
cmp "$out/checks/initial-status.txt" "$out/checks/final-status.txt"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > checks/SHA256SUMS && sha256sum --check --quiet checks/SHA256SUMS)
