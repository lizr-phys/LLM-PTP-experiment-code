#!/bin/bash
# Invoke in the authoritative checkout. Use a new output path for fresh runs.
set -euo pipefail
TOP=/home/lizr/projects/PAISE
SRC=$(cd "$(dirname "$0")" && pwd)
PY=/home/lizr/software/venvs/research-base/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$TOP/src"
cd "$TOP"
case "$1" in
  verify)
    U=$(dirname "$SRC")
    "$PY" -B "$SRC/validate.py"
    ;;
  fresh)
    U=$(mktemp -d "$TOP/results/journal-repeat.XXXXXXXX")
    echo "$U"
    mkdir "$U"/{src,checks,logs,analysis,results}
    cp "$SRC/"*.py "$SRC/"*.sh "$U/src/"
    git rev-parse HEAD >"$U/checks/source-head.txt"
    git status --porcelain --untracked-files=no >"$U/checks/original-status.txt"
    run_recorded() {
      local label="$1" code=0
      shift
      "$@" >"$U/logs/$label.log" 2>&1 || code=$?
      echo "$code" >"$U/logs/$label.exit"
      if test "$code" != 0; then tail -12 "$U/logs/$label.log"; return "$code"; fi
    }
    # The recorded batch used parallel workers. Sequential execution lowers peak RAM.
    for spec in B1-16-16 B3-8-16 B0-8-16;do
      IFS=- read -r arm streams steps <<<"$spec"
      run_recorded "$spec" /usr/bin/time -v "$PY" -B "$U/src/native.py" "$arm" "$streams" "$steps" "$spec"
    done
    run_recorded build-area bash "$U/src/build_area.sh"
    for module in profiles packing pack_grid coverage matched;do
      run_recorded "$module" "$PY" -B -u "$U/src/$module.py"
    done
    run_recorded pack-large "$PY" -B -u "$U/src/pack_grid.py" large
    for module in gate_native mechanisms factorial area convergence natural feedback horizontal payback summarize validate; do
      run_recorded "$module" "$PY" -B -u "$U/src/$module.py"
    done
    ;;
  *) echo 'usage: bash src/reproduce.sh verify | fresh' >&2; exit 2 ;;
esac
