#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
rc=0
(
  cmake -S fast-host-src -B fast-host-build -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_PAISE_STUDY_BACKEND=ON -DBUILD_UPSTREAM_KERNEL_TESTS=OFF
  cmake --build fast-host-build --target paise_study -j1
) > fast-host-build.log 2>&1 || rc=$?
printf '%s\n' "$rc" > fast-host-build.exit
exit "$rc"
