#!/usr/bin/env bash
set -euo pipefail
cd /home/lizr/projects/PAISE
s=results/ablation-scenarios-20261118/v2
o=results/reproduction-active-output-20261117
python=/home/lizr/software/venvs/research-base/bin/python
source_path=$(cat "$s/source-path.txt")
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_arm() {
  local arm=$1 rule=$2 load=$3
  local stat=0
  argv=("$python" scripts/run_active_paise.py --plan "$o/longer-plan.json" --source "$source_path"
      --probe "$o/forwarding-s768" --library build/active-remap/libpaise_study.so --steps 32
      --variant auto --frontend atu_forward --output-path active --key-layout migrate
      --key-copy-policy fill-idle --copy-overlap gpu-tail --feedback-window 8 --feedback-smoothing 0.8
      --feedback "$rule" --return-study "$load" --output "$s/$arm")
  printf '%q ' "${argv[@]}" > "$s/$arm.command"; printf '\n' >> "$s/$arm.command"
  "${argv[@]}" > "$s/$arm.log" 2>&1 || stat=$?
  printf '%s\n' "$stat" > "$s/$arm.exit"
  return "$stat"
}
run_arm fixed-loaded static peer_export & first=$!
run_arm feedback-loaded resident_scoped_subtract peer_export & second=$!
wait "$first" || true
wait "$second" || true
if test "$(cat "$s/fixed-loaded.exit")" != 0 || test "$(cat "$s/feedback-loaded.exit")" != 0; then exit 1; fi
run_arm fixed-idle static idle & first=$!
run_arm feedback-idle resident_scoped_subtract idle & second=$!
wait "$first" || true
wait "$second" || true
test "$(cat "$s/fixed-idle.exit")" = 0 && test "$(cat "$s/feedback-idle.exit")" = 0
