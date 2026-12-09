#!/usr/bin/env python3
"""Complete the registered new-scheduler heatmap with existing simulation paths."""
import argparse
import concurrent.futures
import json
import subprocess
import threading
from pathlib import Path

from run_r2c2_matched import ROOT, dump, sha, stamp, execute as execute_normal
from run_r2c2_matched_resident import execute as execute_resident

PREVIOUS = ROOT / "results/r2c2-matched-20261104"
SOURCE_FILES = [
    "scripts/run_r2c2_new_scheduler_grid.py",
    "scripts/run_r2c2_matched.py",
    "scripts/run_r2c2_matched_resident.py",
    "scripts/analyze_r2c2_matched.py",
    "src/paise/r2c2_matched.py",
    "src/paise/r2c2_matched_resident.py",
    "configs/gem5/r2c2_matched.py",
    "configs/gem5/r2c2_matched_resident.py",
]


def prepare(output):
    if output.exists() or not output.is_relative_to(ROOT / "results"):
        raise ValueError("Choose a fresh project results directory")
    previous_validation = json.loads((PREVIOUS / "analysis/validation.json").read_text())
    if previous_validation["status"] != "passed":
        raise ValueError("Previous study must be validated")
    before = json.loads((PREVIOUS / "provenance-before.json").read_text())
    for name, expected in before["original_runtime_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Original runtime changed " + name)
    reference_index = json.loads(
        (ROOT / "results/r2c2-closedloop-v4-20261030/references.json").read_text()
    )
    references = {}
    cases = []
    for batch in [4, 8, 16, 32]:
        for context in [128, 512, 1024]:
            key = f"b{batch}-c{context}-p1024"
            reference_path = Path(reference_index[key])
            reference = json.loads(reference_path.read_text())
            if reference["status"] != "passed":
                raise ValueError("Unqualified independent reference " + key)
            if reference["hardware_sha256"] != sha(ROOT / "configs/hardware/gpu_trace_512.json"):
                raise ValueError("Reference hardware changed")
            references[key] = {
                "path": str(reference_path),
                "sha256": sha(reference_path),
                "training_seed": reference["seed"],
                "means_ticks": reference["means_ticks"],
            }
            if (batch, context) in {(8, 1024), (32, 1024)}:
                continue
            for policy in ["paper", "probe_freeze"]:
                label = "paper-resident" if policy == "paper" else policy
                cases.append({
                    "name": f"b{batch}-c{context}-s7-d80-{label}-e2000-r32",
                    "stage": "new-scheduler-grid",
                    "policy": policy,
                    "batch": batch,
                    "context": context,
                    "capacity": 1024,
                    "bias": 0.8,
                    "epsilon": 0.2,
                    "samples": 32,
                    "seed": 7,
                })
    before["references"] = references
    runtime = json.loads((PREVIOUS / "resident-extension-runtime.json").read_text())
    for name in SOURCE_FILES:
        runtime[name] = sha(ROOT / name)
    for name, expected in runtime.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Existing runtime changed " + name)
    for item in before["inputs"].values():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("Input changed")
    old_resident_plans = json.loads(
        (PREVIOUS / "resident-baseline-plans-before-controls.json").read_text()
    )
    reused = []
    for batch, tasks in [(8, 64), (32, 32)]:
        baseline = f"b{batch}-c1024-s7-d80-paper-e2000-r{tasks}"
        candidate = f"b{batch}-c1024-s7-d80-probe_freeze-e2000-r{tasks}"
        resident = next(item for item in old_resident_plans["cases"] if item["case"] == baseline)
        decisions = json.loads((PREVIOUS / "cases" / baseline / "paper-decisions.json").read_text())
        expected = resident["resident_allocation"]["plan"]["0"]
        actual = {
            "attention_scores": decisions["actual_static_resources"]["AS"],
            "attention_values": decisions["actual_static_resources"]["AV"],
        }
        if actual != expected:
            raise ValueError("Existing baseline differs from resident Algorithm1")
        if decisions["plans"]["32"]["allocation"]["plan"] != decisions["plans"][str(tasks)]["allocation"]["plan"]:
            raise ValueError("Existing baseline prefix has a different static plan")
        reused.append({
            "batch": batch,
            "context": 1024,
            "source_study": str(PREVIOUS),
            "baseline_case": baseline,
            "candidate_case": candidate,
            "normal_tasks": 32,
            "source_max_tasks": tasks,
            "resident_static_plan_equivalent": True,
            "prefix_is_independent_repeat": False,
        })
    plan = {
        "registered_at_UTC": stamp(),
        "purpose": "Complete the original 4x3 heatmap for the new probe_freeze scheduler",
        "batch_values": [4, 8, 16, 32],
        "context_values": [128, 512, 1024],
        "capacity": 1024,
        "bias": 0.8,
        "epsilon": 0.2,
        "samples": 32,
        "seed": 7,
        "lambda": 0.8,
        "window": 8,
        "hold": 8,
        "max_probes": 64,
        "new_actual_runs": len(cases),
        "cases": cases,
        "reused_cells": reused,
        "primary_metric": "Matched resident Algorithm1 total ticks / new scheduler total ticks",
        "secondary_metric": "Matched resident Algorithm1 formal ticks / new scheduler formal ticks",
        "timing_includes": ["startup", "common initialization", "8 common warmups", "32 normal tasks"],
        "baseline": "Existing literal paper Algorithm1 with model coefficients and sunk resident setup removed from placement incentive",
        "controls": "Identical input, weights, KV, capacity, hardware, clocks, precision, warmups and normal-task count for each pair",
        "all_registered_cells_reported": True,
        "statistics": "One fixed seed and one input state per cell",
        "feedback_hardware_execution_time_modeled": False,
        "context_limit": "1024 for this pretrained GPT2 layer0 fixture",
        "workers": 2,
        "resource_policy": "One serial B32 queue and one serial B4/B8/B16 queue",
    }
    output.mkdir()
    (output / "cases").mkdir()
    dump(output / "plan.json", plan)
    dump(output / "runtime.json", runtime)
    dump(output / "provenance-before.json", {
        **before,
        "at": stamp(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "previous_validation_sha256": sha(PREVIOUS / "analysis/validation.json"),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    })
    print(json.dumps({"prepared": str(output), "runs": len(cases), "reused_cells": len(reused)}), flush=True)


def run(output):
    plan = json.loads((output / "plan.json").read_text())
    before = json.loads((output / "provenance-before.json").read_text())
    runtime = json.loads((output / "runtime.json").read_text())
    for name, expected in {**before["original_runtime_sha256"], **runtime}.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen runtime changed " + name)
    lock = threading.Lock()
    done = []
    failures = []

    def save(status):
        dump(output / "collector.json", {
            "status": status,
            "at": stamp(),
            "planned": len(plan["cases"]),
            "completed": len(done),
            "done": done,
            "failures": failures,
        })

    def queue(cases):
        for case in cases:
            try:
                execute = execute_resident if case["policy"] == "paper" else execute_normal
                result = execute(output, case, runtime, before)
                if result["status"] != "passed":
                    raise ValueError("Case did not complete its workload")
                with lock:
                    done.append(result)
                    save("running")
            except Exception as error:
                with lock:
                    failures.append({"case": case["name"], "error": repr(error)})
                    save("running")
                raise

    save("running")
    queues = [
        [case for case in plan["cases"] if case["batch"] == 32],
        [case for case in plan["cases"] if case["batch"] != 32],
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(queue, cases) for cases in queues]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                print("QUEUE_FAILED", repr(error), flush=True)
    save("passed" if len(done) == len(plan["cases"]) and not failures else "failed")
    if failures:
        raise RuntimeError("Preserved failing attempts " + repr(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["prepare", "run"], required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "prepare":
        prepare(output)
    else:
        if not output.is_relative_to(ROOT / "results"):
            raise ValueError("Project results scope required")
        run(output)
