#!/usr/bin/env bash
set -eu
root=/home/lizr/projects/PAISE
cd "$root"
study=$(cd "$(dirname "$0")" && pwd)
runtime="$root/results/ablation-reviewer-atu-only-20261119/v2/runtime"
reference="$root/results/reproduction-active-output-20261117"
checkpoint="$reference/gpu-longer/20261117T213922543295-gpt2_small-gpu_only-gpu_trace_iccd_1000"
plan="$reference/longer-plan.json"
entry="$runtime/scripts/run_active_paise.py"
library="$root/results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so"
py=/home/lizr/software/venvs/research-base/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
verify_input() {
    local expected="$1" path="$2" actual
    actual=$(sha256sum "$path")
    if [ "${actual%% *}" != "$expected" ]; then
        printf 'Pinned input mismatch: %s\n' "$path" >&2
        return 1
    fi
}
verify_input 002ba322b44431fce35d2b73d31ceea0e91b8225c66144ce5d980b8bdbc3d807 "$entry"
verify_input d3ccab7d3c05b14ecc7592578933dec79fec03742c31563384520167336a4033 "$library"
verify_input e9fb98ee57ba0aca8217a503a363565d96e72fcf084e2fce188ad82e1c48d375 "$runtime/src/pim/attention_session.cpp"
case "${1:-}" in
    gpu-only) variant=gpu_only; frontend=dla; feedback=static; key=absent; probe=probe-s768 ;;
    paise) variant=auto; frontend=dla; feedback=static; key=absent; probe=probe-s768 ;;
    attacc-placement-fast) variant=as_av; frontend=dla; feedback=static; key=absent; probe=probe-s768 ;;
    llm-ptp) variant=auto; frontend=atu_forward; feedback=algorithm1_subtract; key=migrate; probe=forwarding-s768 ;;
    *) printf 'Expected attacc-placement-fast\n' >&2; exit 2 ;;
esac
name="$1"
out="$study/$name"
[ ! -e "$out" ] && [ ! -e "$study/$name.log" ] || exit 2
argv=("$py" -B "$entry" --source "$checkpoint" --plan "$plan" --steps 16
      --variant "$variant" --frontend "$frontend" --output-path active
      --probe "$reference/$probe" --feedback "$feedback" --feedback-window 8
      --feedback-smoothing 0.8 --key-layout "$key" --copy-overlap gpu-tail
      --key-copy-policy fill-idle --library "$library" --output "$out")
{
    printf 'cwd=%q\n' "$PWD"
    printf '%s\n' 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1'
    printf '%q ' "${argv[@]}"
    printf '\n'
} > "$study/$name.command"
rc=0
/usr/bin/time -v -o "$study/$name.resources.txt" "${argv[@]}" > "$study/$name.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$study/$name.exit"
exit "$rc"
