#!/usr/bin/env bash
set -euo pipefail
cd /home/lizr/projects/PAISE
root=results/ablation-scenarios-20261118
previous="$root/v2"
next="$root/stress16"
anchor=results/reproduction-active-output-20261117
py=/home/lizr/software/venvs/research-base/bin/python
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
printf 'QUEUE %s\n' "$(date --iso-8601=seconds)"
while [ ! -f "$previous/driver.exit" ]; do
  prior_driver=$(cat "$previous/driver.pid")
  ps -p "$prior_driver" -o args= | grep -F 'run-pairs.sh' >/dev/null || exit 3
  sleep 15
done
test "$(cat "$previous/driver.exit")" = 0
for arm in fixed-loaded feedback-loaded fixed-idle feedback-idle; do
  test "$(cat "$previous/$arm.exit")" = 0
done
printf 'VERIFY V2 %s\n' "$(date --iso-8601=seconds)"
if [ ! -e "$previous/verified-feedback-study.json" ]; then
  "$py" scripts/verify_feedback_shared_return.py "$previous" > "$previous/verification.log" 2>&1
fi
if [ ! -e "$previous/feedback-shared-return.pdf" ] && [ ! -e "$previous/feedback-shared-return.png" ]; then
  "$py" scripts/plot_feedback_shared_return.py "$previous" > "$previous/plot.log" 2>&1
fi
for file in scripts/run_active_paise.py src/paise/feedback_link_study.py; do
  cmp -- "$file" "$root/source/$file"
done
(cd "$next/source"; sha256sum -c ../queued-source.sha256)
for file in scripts/run_active_paise.py src/paise/feedback_link_study.py scripts/verify_feedback_sharded_pair.py; do
  install -m 644 "$next/source/$file" "$file"
done
sha256sum scripts/run_active_paise.py src/paise/feedback_link_study.py scripts/verify_feedback_sharded_pair.py > "$next/deployed-source.sha256"
"$py" -m unittest discover -s tests -p 'test_feedback*_study.py' -v > "$next/unit.log" 2>&1
"$py" - <<'PY' > "$next/preflight.log" 2>&1
from paise.feedback_link_study import peer_workload
idle, four, sixteen = map(peer_workload, ("idle", "peer_export", "peer_export_sharded"))
assert idle["peer_count"] == 0 and four["peer_count"] == 4 and sixteen["peer_count"] == 16
assert four["bytes_per_peer"] == 2*1024**3 and sixteen["bytes_per_peer"] == 512*1024**2
for arm in (four, sixteen):
    assert arm["peer_count"]*arm["bytes_per_peer"] == 8*1024**3
    print(arm)
PY
printf 'NATIVE STRESS %s\n' "$(date --iso-8601=seconds)"
source_path=$(cat "$previous/source-path.txt")
run_arm() {
  local arm=$1 rule=$2 stat=0
  local argv=("$py" scripts/run_active_paise.py --plan "$anchor/longer-plan.json" --source "$source_path"
      --probe "$anchor/forwarding-s768" --library build/active-remap/libpaise_study.so --steps 16
      --variant auto --frontend atu_forward --output-path active --key-layout migrate
      --key-copy-policy fill-idle --copy-overlap gpu-tail --feedback-window 8 --feedback-smoothing 0.8
      --feedback "$rule" --return-study peer_export_sharded --output "$next/$arm")
  printf '%q ' "${argv[@]}" > "$next/$arm.command"; printf '\n' >> "$next/$arm.command"
  "${argv[@]}" > "$next/$arm.log" 2>&1 || stat=$?
  printf '%s\n' "$stat" > "$next/$arm.exit"
  return "$stat"
}
run_arm fixed-loaded static & first=$!
run_arm feedback-loaded resident_scoped_subtract & second=$!
wait "$first" || true
wait "$second" || true
for arm in fixed-loaded feedback-loaded; do test "$(cat "$next/$arm.exit")" = 0; done
printf 'VERIFY STRESS %s\n' "$(date --iso-8601=seconds)"
"$py" scripts/verify_feedback_sharded_pair.py "$next" --original "$previous" > "$next/verification.log" 2>&1
printf 'DONE %s\n' "$(date --iso-8601=seconds)"
