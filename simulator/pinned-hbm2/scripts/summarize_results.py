#!/usr/bin/env python3
"""Derive a compact report from retained raw run logs, without inventing results."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/stage1-results.json")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Generate experiment reports on Ubuntu")
    runs = []
    for path in sorted((ROOT / "results").glob("*/metadata.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        runs.append({"directory": str(path.parent.relative_to(ROOT)),
                     "argv": metadata["argv"], "exit_code": metadata.get("exit_code"),
                     "outcome": metadata.get("outcome", "running"),
                     "wall_seconds": metadata.get("wall_seconds"), "started_at": metadata["started_at"]})
    backend_runs = [run for run in runs if run["directory"].endswith("-backend-final-tests")]
    upstream_runs = [run for run in runs if run["directory"].endswith("-upstream-kernel-tests-correct-path")]
    sanitizer_runs = [run for run in runs if run["directory"].endswith("-sanitizer-lifetime-final")]
    object_runs = [run for run in runs if run["directory"].endswith("-verified-integration-objects")]
    probes = []
    if backend_runs:
        latest = backend_runs[-1]
        for line in (ROOT / latest["directory"] / "stdout.log").read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"(?:\d+: )?RESULT (\{.*\})", line.strip())
            if match:
                probes.append(json.loads(match.group(1)))
    backend_passed = bool(backend_runs) and backend_runs[-1]["exit_code"] == 0 and len(probes) == 8
    upstream_passed = bool(upstream_runs) and upstream_runs[-1]["exit_code"] == 0 and "[  PASSED  ] 5 tests." in (
        ROOT / upstream_runs[-1]["directory"] / "stdout.log").read_text(encoding="utf-8")
    report = {"schema_version": 1, "scope": "stage1 diagnostic; not PAISE reproduction",
              "diagnostic_configuration": {"pseudo_channels": 1, "pim_ranks": 1, "total_ranks": 2,
                                            "memory_mib": 512, "tck_ns": 1, "precision": "FP16", "seed": 0},
              "backend_tests_passed": backend_passed, "backend_tests": probes,
              "upstream_tests_passed": upstream_passed, "upstream_tests_count": 5 if upstream_passed else None,
              "upstream_configuration": {"pseudo_channels": 64, "pim_ranks": 1, "total_ranks": 2,
                                         "memory_mib": 32768, "tck_ns": 1, "precision": "FP16"},
              "sanitizer_lifetime_passed": bool(sanitizer_runs) and sanitizer_runs[-1]["exit_code"] == 0,
              "sanitizer_scope": "address sanitizer lifetime/destruction; leak checking disabled",
              "integration_objects_compiled": bool(object_runs) and object_runs[-1]["exit_code"] == 0,
              "gem5_opt_linked": (ROOT / "vendor/gem5-pim/build/X86/gem5.opt").is_file(),
              "gem5_integrated_numerical_pipeline_validated": False,
              "paise_reproduced": False, "performance_comparison_valid": False, "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"REPORT={args.output}")
    print(f"BACKEND_PASSED={backend_passed} UPSTREAM_PASSED={upstream_passed}")
    return 0 if backend_passed and upstream_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
