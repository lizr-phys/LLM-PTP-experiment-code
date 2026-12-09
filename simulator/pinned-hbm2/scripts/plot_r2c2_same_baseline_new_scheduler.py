#!/usr/bin/env python3
"""Verify the new scheduler on the original measured traces and draw its heatmap."""
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.r2c2_matched import OnlineController
from run_r2c2_matched import dump, sha, stamp

BATCHES = [4, 8, 16, 32]
CONTEXTS = [128, 512, 1024]


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verified_source(directory, batch, context, mode):
    execution = json.loads((directory / "execution.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    expected = {
        "status": "passed", "batch": batch, "context": context,
        "capacity": 1024, "seed": 7, "samples": 32, "warmup": 8,
        "bias": -0.99, "lambda_value": 0.8, "growth": False, "mode": mode,
    }
    if execution["exit_code"] != 0 or any(result[key] != value for key, value in expected.items()):
        raise ValueError("Original condition mismatch " + str(directory))
    hashes = {}
    for name in ["result.json", "observations.csv", "steps.csv", "theory-before-sampling.json", "events.jsonl"]:
        expected_hash = execution[name.replace(".", "_") + "_sha256"]
        if sha(directory / name) != expected_hash:
            raise ValueError("Original evidence changed " + str(directory / name))
        hashes[name] = expected_hash
    argv = execution["argv"]
    input_path = Path(argv[argv.index("--input") + 1])
    reference_path = Path(argv[argv.index("--reference") + 1])
    if sha(input_path) != result["input_sha256"] or sha(reference_path) != result["reference_sha256"]:
        raise ValueError("Input or independent reference changed")
    if sha(ROOT / "configs/hardware/gpu_trace_512.json") != result["hardware_sha256"]:
        raise ValueError("Hardware changed")
    rows = csv_rows(directory / "observations.csv")
    steps = csv_rows(directory / "steps.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row["step"])].append(row)
    if len(rows) != 64 or len(steps) != 32 or set(grouped) != set(range(1, 33)):
        raise ValueError("Incomplete original workload")
    for step in steps:
        operations = grouped[int(step["step"])]
        if {row["operator"] for row in operations} != {"AS", "AV"} or len(operations) != 2:
            raise ValueError("Operator coverage")
        total = sum(int(row["actual_ticks"]) for row in operations)
        total += int(step["maintenance_ticks"]) + int(step["softmax_scale_ticks"])
        if total != int(step["total_ticks"]):
            raise ValueError("Original step timing does not close")
    if sum(int(step["total_ticks"]) for step in steps) != result["formal_ticks"]:
        raise ValueError("Original formal timing does not close")
    events_total = 0
    end = None
    for line in (directory / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if end is not None and end != event["start_tick"]:
            raise ValueError("Gap in original executed events")
        if event["end_tick"] - event["start_tick"] != event["duration_ticks"]:
            raise ValueError("Original event duration")
        end = event["end_tick"]
        events_total += event["duration_ticks"]
    final_tick = int(re.findall(r"^finalTick\s+(\d+)", (directory / "m5out/stats.txt").read_text(), re.M)[-1])
    if events_total != result["formal_ticks"] or end != final_tick:
        raise ValueError("Original simulator timing mismatch")
    pim_count = sum(row["resource"] == "pim" for row in rows)
    if result["checks"]["pim_bitwise"] != 16 + pim_count:
        raise ValueError("Original PIM numerical coverage")
    if result["checks"].get("gpu_numerical", 0) != len(rows) - pim_count:
        raise ValueError("Original GPU numerical coverage")
    if result["scheduler_timing_overhead_simulated"]:
        raise ValueError("Trace equivalence assumes unmodeled scheduler execution time")
    manifest = {
        "directory": str(directory),
        "execution_sha256": sha(directory / "execution.json"),
        "source_hashes": hashes,
        "stats_sha256": sha(directory / "m5out/stats.txt"),
        "input_path": str(input_path),
        "reference_path": str(reference_path),
    }
    return result, rows, manifest


def render(records, output):
    matrix = np.array([
        [next(row["speedup"] for row in records if row["batch"] == batch and row["context"] == context)
         for context in CONTEXTS]
        for batch in BATCHES
    ])
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    figure, axis = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
    colored = axis.imshow(
        matrix, cmap="Blues", aspect="auto", interpolation="nearest",
        vmin=1.0, vmax=1.85,
    )
    axis.set(
        xticks=range(3), xticklabels=CONTEXTS,
        yticks=range(4), yticklabels=BATCHES,
        xlabel="Fixed logical context (tokens)", ylabel="Batch",
    )
    for i in range(4):
        for j in range(3):
            value = matrix[i, j]
            axis.text(
                j, i, f"{value:.2f}x", ha="center", va="center",
                color="white" if colored.norm(value) > 0.55 else "#252525",
                fontsize=8,
            )
    axis.set_title(
        "New scheduler (epsilon 20%, trace-verified)\n"
        "Capacity 1024, prediction bias -99%, R32",
        fontsize=9,
    )
    colorbar = figure.colorbar(colored, ax=axis)
    colorbar.set_label("Fixed / new scheduler fragment time")
    exports = []
    for extension in ["png", "pdf", "svg"]:
        path = output / ("new-scheduler-heatmap." + extension)
        figure.savefig(path, dpi=600)
        exports.append({"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
    plt.close(figure)
    dump(output / "exports.json", exports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = args.original_study.resolve()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "results"):
        raise ValueError("Choose a fresh project results directory")
    if json.loads((study / "derived/analysis.json").read_text())["status"] != "passed":
        raise ValueError("Qualified original study required")
    guards = json.loads(
        (ROOT / "results/r2c2-matched-20261104/provenance-before.json").read_text()
    )["original_runtime_sha256"]
    for name, expected_hash in guards.items():
        if sha(ROOT / name) != expected_hash:
            raise ValueError("Protected physical runtime changed " + name)
    contract = {
        "claim": "New algorithm speedup relative to the identical original fixed-policy fragment baseline",
        "archetype": "quantitative grid",
        "backend": "Python matplotlib",
        "algorithm": "probe_freeze",
        "epsilon": 0.2,
        "initial_bias": -0.99,
        "capacity": 1024,
        "normal_tasks": 32,
        "warmups": 8,
        "seed": 7,
        "lambda": 0.8,
        "window": 8,
        "hold": 8,
        "metric": "Original fixed formal ticks / new scheduler formal ticks",
        "timing_evidence": "Actual original traces reused only when all 64 new controller decisions match the executed resources",
        "new_independent_simulator_runs": 0,
        "scheduler_hardware_execution_time_modeled": False,
        "statistics": "One fixed seed and one input state per cell, no confidence intervals",
        "exports": "4.8 by 3.3 inches, 600dpi PNG, editable SVG and TrueType PDF",
        "color_limits": [1.0, 1.85],
        "protected_runtime_files": len(guards),
        "source_sha256": sha(Path(__file__)),
        "controller_sha256": sha(ROOT / "src/paise/r2c2_matched.py"),
    }
    output.mkdir()
    dump(output / "figure-contract.json", contract)
    paired_original = csv_rows(study / "derived/paired-performance.csv")
    cells = []
    replay = []
    controllers = []
    manifest = []
    checked = 0
    for batch in BATCHES:
        for context in CONTEXTS:
            stem = f"scale-b{batch}-c{context}-s7-l80-e-99-"
            fixed, _, fixed_manifest = verified_source(study / "cases" / (stem + "fixed"), batch, context, "fixed")
            original, rows, online_manifest = verified_source(study / "cases" / (stem + "online"), batch, context, "online")
            manifest.extend([fixed_manifest, online_manifest])
            for identity in ["input_sha256", "reference_sha256", "hardware_sha256", "tick_hz", "initialization_ticks"]:
                if fixed[identity] != original[identity]:
                    raise ValueError("Original pair differs in " + identity)
            first = {op: next(row for row in rows if row["operator"] == op) for op in ["AS", "AV"]}
            prediction = {op: float(row["predicted_ticks"]) for op, row in first.items()}
            gpu = {op: float(row["gpu_cost_ticks"]) for op, row in first.items()}
            new = OnlineController(prediction, gpu, "probe_freeze", 0.2)
            old = OnlineController(prediction, gpu, "online", 0.2)
            grouped = defaultdict(list)
            for row in rows:
                grouped[int(row["step"])].append(row)
            for step in range(1, 33):
                new_choice = new.choose()
                old_choice = old.choose()
                for row in grouped[step]:
                    op = row["operator"]
                    if float(row["predicted_ticks"]) != prediction[op] or float(row["gpu_cost_ticks"]) != gpu[op]:
                        raise ValueError("Nonstationary prediction or GPU model")
                    if old_choice[op] != row["resource"] or abs(old.states[op].feedback.eta - float(row["eta_before"])) > 1e-10:
                        raise ValueError("Original controller reconstruction failed")
                    if new_choice[op] != row["resource"]:
                        raise ValueError(f"New execution diverges at B{batch} C{context} step {step} {op}; run a fresh simulator")
                    before_eta = new.states[op].feedback.eta
                    calls_before = new.calls
                    new.observe(op, row["resource"], int(row["actual_ticks"]), step)
                    old.observe(op, row["resource"], int(row["actual_ticks"]), step)
                    if abs(old.states[op].feedback.eta - float(row["eta_after"])) > 1e-10:
                        raise ValueError("Original feedback reconstruction failed")
                    replay.append({
                        "batch": batch, "context": context, "step": step, "operator": op,
                        "actual_resource": row["resource"], "new_resource": new_choice[op],
                        "actual_ticks_reused": int(row["actual_ticks"]),
                        "prediction_base": prediction[op],
                        "new_eta_before": before_eta, "new_eta_after": new.states[op].feedback.eta,
                        "feedback_called": new.calls > calls_before, "frozen_after": new.frozen[op],
                    })
                    checked += 1
            old_speedup = fixed["formal_ticks"] / original["formal_ticks"]
            published = next(
                row for row in paired_original
                if row["fixed_case"] == stem + "fixed" and row["mode"] == "online"
            )
            if abs(old_speedup - float(published["actual_speedup"])) > 1e-12:
                raise ValueError("Original heatmap reconstruction failed")
            new_ticks = original["formal_ticks"]
            speedup = fixed["formal_ticks"] / new_ticks
            incremental = original["formal_ticks"] / new_ticks
            if abs(old_speedup * incremental - speedup) > 1e-12:
                raise ValueError("Same-baseline speedup identity failed")
            cells.append({
                "batch": batch, "context": context, "capacity": 1024, "seed": 7,
                "initial_bias": -0.99, "epsilon": 0.2, "normal_tasks": 32,
                "fixed_fragment_ticks": fixed["formal_ticks"],
                "old_online_fragment_ticks": original["formal_ticks"],
                "new_scheduler_fragment_ticks": new_ticks,
                "tick_hz": original["tick_hz"],
                "old_speedup": old_speedup,
                "incremental_speedup_vs_old": incremental,
                "speedup": speedup,
                "old_feedback_calls": old.calls,
                "new_feedback_calls": new.calls,
                "path_equal": True,
                "timing_kind": "verified_actual_trace_equivalence",
                "fixed_case": stem + "fixed", "trace_source_case": stem + "online",
            })
            controllers.append({"batch": batch, "context": context, "states": new.report()})
    write_csv(output / "new-scheduler-heatmap-data.csv", cells)
    write_csv(output / "new-controller-replay.csv", replay)
    dump(output / "controller-states.json", controllers)
    dump(output / "evidence-manifest.json", manifest)
    validation = {
        "status": "passed", "at": stamp(),
        "verified_original_actual_runs": len(manifest),
        "verified_new_controller_decisions": checked,
        "same_execution_paths": len(cells),
        "same_baseline_identity": "S_new = S_old * (T_old / T_new)",
        "new_independent_simulator_runs": 0,
        "all_twelve_measured_traces_qualified": True,
        "performance_derivation": "Exact actual-trace equivalence in the existing deterministic timing model",
        "all_old_controller_states_reconstructed": True,
        "all_new_feedback_uses_only_completed_actual_PIM_work": True,
        "scheduler_hardware_execution_time_modeled": False,
        "all_speedups_at_least_one": all(row["speedup"] >= 1 for row in cells),
        "all_incremental_speedups": sorted({row["incremental_speedup_vs_old"] for row in cells}),
        "data_sha256": sha(output / "new-scheduler-heatmap-data.csv"),
        "replay_sha256": sha(output / "new-controller-replay.csv"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "runtime_sha256": {name: sha(ROOT / name) for name in [
            "src/paise/r2c2_matched.py", "src/paise/r2c2_epsilon.py",
            "src/paise/r2c2_feedback.py", "src/paise/r2c2_closedloop.py",
            str(Path(__file__).relative_to(ROOT)),
        ]},
    }
    dump(output / "validation.json", validation)
    render(cells, output)
    print(json.dumps({"validation": validation, "heatmap": [[row["speedup"] for row in cells if row["batch"] == batch] for batch in BATCHES]}, indent=2))


if __name__ == "__main__":
    main()
