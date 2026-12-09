#!/usr/bin/env python3
"""Check saved outputs after removing idle PIM ticks from GPU-only runs."""
import argparse, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--half", type=Path, required=True)
    args = parser.parse_args()
    paths = [p.resolve() for p in [args.reference, args.baseline, args.half]]
    runs = []
    for path in paths:
        execution = json.loads((path / "execution.json").read_text())
        result = json.loads((path / "result.json").read_text())
        assert execution["completed"] and execution["exit_code"] == 0
        assert result["mode"] == "gpu_only"
        assert all(check["complete"] for check in result["operator_count_checks"])
        runs.append(result)
    reference_check = json.loads((paths[0] / "numerical_reference_check.json").read_text())
    assert reference_check["passed"]
    arrays = [np.load(path / "numerical.npz", allow_pickle=False) for path in paths]
    assert set(arrays[0].files) == set(arrays[1].files) == set(arrays[2].files)
    checks = {name: all(np.array_equal(arrays[0][name], other[name])
                       for other in arrays[1:]) for name in arrays[0].files}
    assert all(checks.values()), checks
    assert runs[0]["timing"] == runs[1]["timing"]
    for key in ["model", "seed", "batch", "input_length", "output_length",
                "data_kind", "operator_count_checks", "workload_checks"]:
        assert runs[0][key] == runs[1][key] == runs[2][key], key
    assert runs[1]["unused_pim_omitted"] and runs[2]["unused_pim_omitted"]
    result = dict(passed=True, array_bitwise_equal=checks,
                  baseline_timing_unchanged=True,
                  reference_check=reference_check,
                  runs=[dict(directory=str(path.relative_to(ROOT)),
                             hardware=run["hardware"]["name"],
                             simulated_ticks=run["timing"]["simulated_ticks"],
                             simulated_seconds=run["timing"]["simulated_seconds"])
                        for path,run in zip(paths,runs)],
                  scope="Saved GPU-only tensors; architectural GPU model; no PAISE/Ideal comparison")
    (ROOT / "reports/gpu-only-optimization-check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("RESULT " + json.dumps(result))
if __name__ == "__main__":
    main()
