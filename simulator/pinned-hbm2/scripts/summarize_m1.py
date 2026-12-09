#!/usr/bin/env python3
"""Summarize actual completed short runs; do not certify deferred M1 experiments."""
import datetime, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def latest(label):
    paths = sorted((ROOT / "results").glob("*-" + label))
    if not paths: return None
    path = paths[-1]
    meta = json.loads((path / "metadata.json").read_text())
    record = dict(directory=str(path.relative_to(ROOT)), argv=meta["argv"],
                  exit_code=meta.get("exit_code"), outcome=meta.get("outcome", "interrupted"),
                  wall_seconds=meta.get("wall_seconds"), seed=meta["seed"])
    output = (path / "stdout.log").read_text(errors="replace")
    numerical = []
    for line in output.splitlines():
        marker = line.find("RESULT {")
        if marker >= 0:
            try: numerical.append(json.loads(line[marker + 7:]))
            except json.JSONDecodeError: pass
    record["numerical_records"] = numerical
    record["ctest_all_passed"] = "100% tests passed" in output
    record["upstream_five_passed"] = "[  PASSED  ] 5 tests." in output
    return record
def main():
    labels = ["m1-start-audit", "m1-backend-current-build", "m1-backend-current-tests",
              "m1-upstream-correct-cwd", "m1-gpt2-workload-checks", "m1-gpt2-qkv-backend-shape",
              "m1-layout-ini-validation", "m1-scheduler-stats-tests", "m1-cli-all-plans",
              "m1-asan-tensor-tests", "m1-gem5-link-reuse-includes",
              "m1-controller-poc-compile", "m1-gem5-final-link",
              "m1-se-cached-small", "m1-se-cached-large", "m1-se-slowbus-small", "m1-se-negative",
              "m1-tensor-gem5-baseline", "m1-tensor-gem5-half", "m1-integration-verified",
              "m1-gpu-baseline-reference", "m1-gpu-only-optimization-check",
              "m1-final-patch-export", "m1-final-patch-restore", "m1-final-workspace-audit",
              "m1-short-diagnostic-plot", "m1-gpu-only-short-plot"]
    records = {label: latest(label) for label in labels}
    gate = json.loads((ROOT / "reports/integration-current.json").read_text())
    gpu_check = json.loads((ROOT / "reports/gpu-only-optimization-check.json").read_text())
    integrated = gate.get("integrated_nonzero_gemv_passed", False)
    gpu_passed = gpu_check["passed"]
    m1 = []
    for path in sorted((ROOT / "results/m1").glob("*/execution.json")):
        execution = json.loads(path.read_text())
        entry = dict(directory=str(path.parent.relative_to(ROOT)), **execution)
        if execution.get("completed") and (path.parent / "result.json").exists():
            run = json.loads((path.parent / "result.json").read_text())
            entry.update(mode=run["mode"], hardware=run["hardware"]["name"], timing=run["timing"])
        m1.append(entry)
    index = []
    for path in sorted((ROOT / "results").glob("*/metadata.json")):
        meta = json.loads(path.read_text())
        index.append(dict(directory=str(path.parent.relative_to(ROOT)), argv=meta["argv"],
                          cwd=meta["cwd"], exit_code=meta.get("exit_code"),
                          outcome=meta.get("outcome", "interrupted"),
                          wall_seconds=meta.get("wall_seconds"), seed=meta["seed"]))
    (ROOT / "reports/log-index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    result = dict(schema_version=2, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status="M1 acceptance not achieved", branch="paise/m1-baseline",
        user_constraint="finish with bounded short tests; long PAISE/Ideal and Llama experiments deferred",
        records=records, integration=gate, gpu_only_check=gpu_check, m1_executions=m1,
        raw_log_index="reports/log-index.json", acceptance=[
            dict(id=1,item="gem5 + PIM integration",passed=integrated),
            dict(id=2,item="nonzero GEMV, coherent writeback, event-clock timing",passed=integrated),
            dict(id=3,item="Scheduler/DLA/IB/KV validated in full hybrid pipeline",passed=False,
                 note="implemented; short module and backend tests passed; full PAISE pipeline untested"),
            dict(id=4,item="full-shape GPT-2 decoding workload executes correctly",passed=gpu_passed,
                 note="12-layer GPU-only one-token simulation and two-token numerical reference; untrained weights"),
            dict(id=5,item="same-workload GPU-only vs PAISE comparison",passed=False),
            dict(id=6,item="PAISE vs Ideal correctness and timing comparison",passed=False),
            dict(id=7,item="at least two hardware configurations basic validation",passed=gpu_passed and integrated,
                 note="both resident PIM API tests and GPU-only decoding passed; full hybrid sensitivity untested"),
            dict(id=8,item="end-to-end DLA/transfer comparative results",passed=False,
                 note="actual GPU-only model time and backend cycle/byte probes available; full M1 comparison absent"),
            dict(id=9,item="all M1 experiments reproducible with completed evidence",passed=False,
                 note="short commands/logs reproducible; complete comparison not run")],
        llama2=dict(code_and_plan_present=True,full_numerical_decode_tested=False,simulated=False),
        gpu_model=dict(kind="device architectural resource model",empirically_calibrated=False,
                       prediction_error=None,llm_ptp_comparability_verified=False),
        history_notes=[
            "Wrong gtest filter exited0 with zero tests; excluded; corrected cwd passed five tests",
            "Cumulative patch omissions were caught and corrected by virtual-index restore tests",
            "Early seed0 log superseded by explicit seed7 reference",
            "Build timeouts, interrupted VM build, and compiler warnings preserved",
            "DMA cache-coherence panics corrected with CleanInvalidReq targeted to DST_POC; two cached sizes passed",
            "Old half-bandwidth GPU-only run timed out180s; idle PIM ticks omitted, unchanged baseline tensors/ticks verified",
            "First saved-output check failed only while formatting a relative path; corrected check passed"])
    (ROOT / "reports/m1-short-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status=result["status"],integration=integrated,gpu_only=gpu_passed,
                         raw_log_count=len(index)),ensure_ascii=False))
if __name__ == "__main__": main()
