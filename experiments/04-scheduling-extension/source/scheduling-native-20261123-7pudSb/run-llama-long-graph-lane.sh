#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH=/home/lizr/projects/PAISE/src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
py=/home/lizr/software/venvs/research-base/bin/python
out=llama-c1024-r200-graphs
mkdir -p -- "$out"
exec 9>"$out/graph.lock"
flock -n 9
test "$(cat llama-long-graph-smoke.exit)" = 0

live_worker() {
    local pid_file="$1" pattern="$2" pid
    test -s "$pid_file" || return 1
    read -r pid < "$pid_file"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    ps -p "$pid" -o args= | grep -Fq "$pattern"
}

echo "Waiting for native R200 endpoint receipts $(date -Is)"
while [ ! -s llama-c1024-r200-endpoints.exit ]; do
    live_worker llama-c1024-r200-endpoints.pid run-llama-endpoint-lane.sh || {
        echo "Endpoint worker exited without a terminal receipt" >&2; exit 2;
    }
    sleep 30
done
test "$(cat llama-c1024-r200-endpoints.exit)" = 0
test -s llama-c1024-r200-endpoints/summary.json

echo "One heavy numerical graph lane on this VM $(date -Is)"
while live_worker exact-layer-replay/paired-cached.pid run-paired-cached.sh ||
      live_worker gpt-c512-r64.graphs.pid run-gpt-long-graphs.sh; do
    sleep 30
done

for seed in 93611 93629; do
    test ! -s "$out/seed-$seed/comparison.json" || continue
    for waiting in $(seq 1 60); do
        available=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
        if test "$available" -ge 2350000; then break; fi
        sleep 30
    done
    test "$available" -ge 2350000
    disk=$(df -Pk . | awk 'NR==2 {print $4}')
    test "$disk" -ge 405000
    echo "GRAPH R200 seed=$seed memory_kib=$available disk_kib=$disk $(date -Is)"
    rc=0
    /usr/bin/time -v -o "$out/seed-$seed.resources.txt" nice -n 12 "$py" \
        ./run-llama-long-graph.py --seed "$seed" --out "$out/seed-$seed" \
        > "$out/seed-$seed.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$out/seed-$seed.exit"
    test "$rc" = 0 || exit "$rc"
done

