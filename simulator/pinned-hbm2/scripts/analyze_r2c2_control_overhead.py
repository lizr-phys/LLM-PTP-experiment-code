#!/usr/bin/env python3
"""Analyze paired host measurements and clearly labeled serial timing estimates."""
import argparse
import cProfile
import csv
import io
import json
import os
import pstats
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark_r2c2_control_overhead import ROOT, VARIANTS, construct, drive_legacy, drive_new, dump, sha, stamp


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def estimate(values, bootstrap_indices):
    array = np.asarray(values, dtype=float)
    center = float(np.median(array))
    bootstrapped = np.median(array[bootstrap_indices], axis=1)
    lower, upper = np.percentile(bootstrapped, [2.5, 97.5])
    return center, float(lower), float(upper)


def add_estimate(record, name, values, bootstrap_indices):
    center, lower, upper = estimate(values, bootstrap_indices)
    record[name] = center
    record[name + "_low95"] = lower
    record[name + "_high95"] = upper


def profile_and_calibrate(study, output, traces):
    previous_affinity = os.sched_getaffinity(0)
    cpu = json.loads((study / "plan.json").read_text())["cpu_affinity"]
    os.sched_setaffinity(0, {cpu})
    floors = []
    for _ in range(10000):
        start_wall = time.perf_counter_ns()
        start_cpu = time.thread_time_ns()
        elapsed_cpu = time.thread_time_ns() - start_cpu
        elapsed_wall = time.perf_counter_ns() - start_wall
        floors.append((elapsed_wall, elapsed_cpu))
    dump(output / "timer-calibration.json", {
        "median_empty_pair_wall_ns": statistics.median(item[0] for item in floors),
        "median_empty_pair_cpu_ns": statistics.median(item[1] for item in floors),
        "batch_repetitions": 128,
        "empty_timer_cost_subtracted": False,
        "calibration_cpu_affinity": [cpu],
    })
    trace = next(item for item in traces if item["batch"] == 8 and item["context"] == 1024)
    profiles = []
    for variant in ("online", "new_1pct", "new_20pct"):
        states = [construct(trace, variant) for _ in range(128)]
        drive = drive_legacy if variant == "online" else drive_new
        profiler = cProfile.Profile()
        profiler.enable()
        for state in states:
            drive(trace, state, variant == "online")
        profiler.disable()
        buffer = io.StringIO()
        stats = pstats.Stats(profiler, stream=buffer).strip_dirs().sort_stats("cumulative")
        stats.print_stats(24)
        (output / ("profile-" + variant + ".txt")).write_text(buffer.getvalue())
        operations = []
        for (filename, line, name), (primitive, calls, own, cumulative, callers) in stats.stats.items():
            if "r2c2" in filename:
                operations.append({
                    "function": filename + ":" + str(line) + " " + name,
                    "calls": calls,
                    "instrumented_own_seconds": own,
                    "instrumented_cumulative_seconds": cumulative,
                })
        profiles.append({"variant": variant, "note": "Profiler timings are diagnostic and excluded from primary latency measurements", "operations": operations})
        del states, state
    dump(output / "profile-function-counts.json", profiles)
    os.sched_setaffinity(0, previous_affinity)


def plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    batches = [4, 8, 16, 32]
    contexts = [128, 512, 1024]
    figures = [
        (
            "new-scheduler-with-control-costs", "new20_vs_fixed_serial",
            "New scheduler, epsilon = 20%\nSerial estimate with measured host control",
            "Fixed / new total fragment time",
        ),
        (
            "epsilon-extra-speedup", "new20_vs_1pct_serial",
            "Benefit of relaxing 1% to 20%\nSerial estimate with measured host control",
            "1% / 20% total fragment time",
        ),
    ]
    exports = []
    for name, metric, title, colorbar_label in figures:
        matrix = np.array([
            [next(row[metric] for row in rows if row["batch"] == batch and row["context"] == context)
             for context in contexts]
            for batch in batches
        ])
        lower = min(1.0, np.floor(matrix.min() * 100) / 100)
        upper = max(1.01, np.ceil(matrix.max() * 100) / 100)
        figure, axis = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
        colored = axis.imshow(matrix, cmap="Blues", vmin=lower, vmax=upper, aspect="auto", interpolation="nearest")
        axis.set(
            xticks=range(3), xticklabels=contexts, yticks=range(4), yticklabels=batches,
            xlabel="Fixed logical context (tokens)", ylabel="Batch",
        )
        axis.set_title(title, fontsize=9)
        for i in range(4):
            for j in range(3):
                axis.text(
                    j, i, f"{matrix[i, j]:.3f}x", ha="center", va="center",
                    color="white" if colored.norm(matrix[i, j]) > 0.55 else "#252525",
                    fontsize=8,
                )
        bar = figure.colorbar(colored, ax=axis)
        bar.set_label(colorbar_label)
        figure.canvas.draw()
        for extension in ("png", "pdf", "svg"):
            path = output / (name + "." + extension)
            figure.savefig(path, dpi=600)
            exports.append({"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
        plt.close(figure)
    dump(output / "figure-exports.json", exports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    output = study / "analysis"
    if output.exists():
        raise ValueError("Preserve existing analysis")
    plan = json.loads((study / "plan.json").read_text())
    collector = json.loads((study / "collector.json").read_text())
    if collector["status"] != "passed" or collector["completed_processes"] != 7:
        raise ValueError("Seven completed benchmark processes required")
    before = json.loads((study / "provenance-before.json").read_text())
    for name, expected in {**before["original_runtime_sha256"], **json.loads((study / "runtime.json").read_text())}.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen runtime changed " + name)
    if sha(study / "traces.json") != before["trace_sha256"]:
        raise ValueError("Trace cache changed")
    manifest = json.loads((study / "evidence-manifest.json").read_text())
    for item in manifest:
        directory = Path(item["directory"])
        if sha(directory / "execution.json") != item["execution_sha256"]:
            raise ValueError("Original execution receipt changed")
        for name, expected in item["source_hashes"].items():
            if sha(directory / name) != expected:
                raise ValueError("Original actual trace changed")
    qualification = json.loads((study / "qualification.json").read_text())
    if qualification["status"] != "passed" or len(qualification["items"]) != 48 or qualification["verified_decisions"] != 3072:
        raise ValueError("Controller qualification coverage")
    traces = json.loads((study / "traces.json").read_text())
    groups = defaultdict(dict)
    all_measurements = []
    for replicate in range(7):
        directory = study / "workers" / f"replicate-{replicate:02d}"
        receipt = json.loads((directory / "execution.json").read_text())
        if receipt["status"] != "passed" or sha(directory / "measurements.csv") != receipt["measurements_sha256"]:
            raise ValueError("Changed benchmark measurements")
        rows = csv_rows(directory / "measurements.csv")
        if len(rows) != 31 * 12 * 4 or receipt["measurements"] != len(rows):
            raise ValueError("Benchmark coverage")
        if receipt["cpu_affinity"] != [plan["cpu_affinity"]] or not receipt["gc_enabled"]:
            raise ValueError("Benchmark CPU or GC settings changed")
        for row in rows:
            if int(row["repetitions"]) != 128:
                raise ValueError("Different timed batch repetitions")
            key = (replicate, int(row["block"]), row["name"])
            if row["variant"] in groups[key]:
                raise ValueError("Duplicate paired method")
            groups[key][row["variant"]] = row
            all_measurements.append(row)
    if len(groups) != 7 * 31 * 12 or any(set(item) != set(VARIANTS) for item in groups.values()):
        raise ValueError("Incomplete paired blocks")
    ratios = []
    costs = defaultdict(list)
    for (replicate, block, name), methods in groups.items():
        trace = next(item for item in traces if item["name"] == name)
        host = {variant: float(row["control_wall_ns_per_32_tasks"]) for variant, row in methods.items()}
        host_cpu = {variant: float(row["control_cpu_ns_per_32_tasks"]) for variant, row in methods.items()}
        setup = {variant: float(row["setup_wall_ns_per_controller"]) for variant, row in methods.items()}
        formal = {variant: trace["formal_ticks"][variant] / trace["tick_hz"] * 1e9 + host[variant] for variant in VARIANTS}
        full = {variant: trace["total_ticks"][variant] / trace["tick_hz"] * 1e9 + host[variant] + setup[variant] for variant in VARIANTS}
        if min(host.values()) <= 0 or min(host_cpu.values()) <= 0 or min(setup.values()) <= 0:
            raise ValueError("Nonpositive measured latency")
        ratio = {
            "replicate": replicate, "block": block, "name": name,
            "batch": trace["batch"], "context": trace["context"],
            "epsilon_host_speedup": host["new_1pct"] / host["new_20pct"],
            "epsilon_host_cpu_speedup": host_cpu["new_1pct"] / host_cpu["new_20pct"],
            "new20_vs_old_host_speedup": host["online"] / host["new_20pct"],
            "new20_vs_fixed_serial": formal["fixed"] / formal["new_20pct"],
            "old_vs_fixed_serial": formal["fixed"] / formal["online"],
            "new20_vs_old_serial": formal["online"] / formal["new_20pct"],
            "new20_vs_1pct_serial": formal["new_1pct"] / formal["new_20pct"],
            "new20_vs_fixed_full_serial": full["fixed"] / full["new_20pct"],
            "new20_vs_old_full_serial": full["online"] / full["new_20pct"],
            "new20_vs_1pct_full_serial": full["new_1pct"] / full["new_20pct"],
        }
        if abs(ratio["old_vs_fixed_serial"] * ratio["new20_vs_old_serial"] - ratio["new20_vs_fixed_serial"]) > 1e-12:
            raise ValueError("Same-baseline speedup identity failed")
        ratios.append(ratio)
        for variant, row in methods.items():
            costs[(name, variant, replicate)].append({
                key: float(row[key])
                for key in [
                    "setup_wall_ns_per_controller", "setup_cpu_ns_per_controller",
                    "control_wall_ns_per_32_tasks", "control_cpu_ns_per_32_tasks",
                ]
            })
    rng = np.random.default_rng(20261104)
    bootstrap = rng.integers(0, 7, size=(5000, 7))
    ratio_metrics = [key for key in ratios[0] if key not in {"replicate", "block", "name", "batch", "context"}]
    process_ratios = []
    for trace in traces:
        for replicate in range(7):
            selected = [row for row in ratios if row["name"] == trace["name"] and row["replicate"] == replicate]
            process_ratios.append({
                "replicate": replicate, "name": trace["name"], "batch": trace["batch"], "context": trace["context"],
                **{metric: statistics.median(row[metric] for row in selected) for metric in ratio_metrics},
            })
    summary = []
    for trace in traces:
        row = {"name": trace["name"], "batch": trace["batch"], "context": trace["context"]}
        selected = [item for item in process_ratios if item["name"] == trace["name"]]
        row["device_only_fixed_over_online"] = trace["formal_ticks"]["fixed"] / trace["formal_ticks"]["online"]
        for metric in ratio_metrics:
            add_estimate(row, metric, [item[metric] for item in selected], bootstrap)
        summary.append(row)
    cost_summary = []
    cost_metrics = list(next(iter(costs.values()))[0])
    for trace in traces:
        for variant in VARIANTS:
            row = {"name": trace["name"], "batch": trace["batch"], "context": trace["context"], "variant": variant}
            for metric in cost_metrics:
                values = [
                    statistics.median(item[metric] for item in costs[(trace["name"], variant, replicate)]) / 1000
                    for replicate in range(7)
                ]
                add_estimate(row, metric.replace("_ns_", "_us_"), values, bootstrap)
            cost_summary.append(row)
    output.mkdir()
    write_csv(output / "control-costs.csv", cost_summary)
    write_csv(output / "speedup-summary.csv", summary)
    write_csv(output / "paired-block-comparisons.csv", ratios)
    write_csv(output / "paired-process-comparisons.csv", process_ratios)
    profile_and_calibrate(study, output, traces)
    validation = {
        "status": "passed", "at": stamp(),
        "fresh_host_processes": 7, "paired_blocks_per_process": 31,
        "measured_batches": len(all_measurements),
        "measured_32_task_control_executions": len(all_measurements) * 128,
        "original_actual_device_source_runs": len(manifest),
        "qualified_controller_decisions_before_benchmark": 3072,
        "controller_object_lifetime_verified_outside_timed_regions": True,
        "all_registered_points_reported": True,
        "same_baseline_speedup_identity_verified_per_paired_block": True,
        "new_independent_device_simulations": 0,
        "new_host_implementation_timing_measurements": True,
        "composite_is_serial_host_control_estimate": True,
        "target_GPU_controller_timing_calibrated": False,
        "timing_CI_scope": "CPU process variation conditional on fixed simulated device times",
        "protected_runtime_files": len(before["original_runtime_sha256"]),
        "source_sha256": sha(Path(__file__)),
        "speedup_summary_sha256": sha(output / "speedup-summary.csv"),
        "control_costs_sha256": sha(output / "control-costs.csv"),
    }
    dump(output / "validation.json", validation)
    dump(output / "summary.json", {"validation": validation, "points": summary, "costs": cost_summary})
    plot(output, summary)
    print(json.dumps({
        "validation": validation,
        "long_context_points": [
            {key: row[key] for key in ["batch", "context", "epsilon_host_speedup", "new20_vs_fixed_serial", "new20_vs_old_serial", "new20_vs_1pct_serial"]}
            for row in summary if row["context"] == 1024
        ],
        "B8C1024_costs_us": [
            {key: row[key] for key in ["variant", "control_wall_us_per_32_tasks", "control_cpu_us_per_32_tasks", "setup_wall_us_per_controller"]}
            for row in cost_summary if row["batch"] == 8 and row["context"] == 1024
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
