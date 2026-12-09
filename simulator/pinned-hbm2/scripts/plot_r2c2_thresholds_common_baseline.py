#!/usr/bin/env python3
"""Compare stopping thresholds with an identical fixed-policy timing baseline."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_r2c2_control_overhead import ROOT, dump, sha, stamp
from analyze_r2c2_control_overhead import write_csv, add_estimate


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / "results"):
        raise ValueError("Fresh project results directory required")
    validation = json.loads((study / "analysis/validation.json").read_text())
    if validation["status"] != "passed" or validation["fresh_host_processes"] != 7:
        raise ValueError("Qualified seven-process study required")
    contract = {
        "claim": "Compare 1% and 20% thresholds with the same numerator and timing scope",
        "archetype": "quantitative grid",
        "backend": "Python matplotlib",
        "panels": {
            "a": "Fixed device time / new 1% device time",
            "b": "Fixed device time / new 20% device time",
            "c": "(Fixed device + fixed host control) / (new 1% device + new 1% host control)",
            "d": "(Fixed device + fixed host control) / (new 20% device + new 20% host control)",
        },
        "within_row_baseline_and_timing_identical": True,
        "initial_bias": -0.99,
        "capacity": 1024,
        "seed": 7,
        "normal_tasks": 32,
        "setup_and_warmup_excluded_from_formal_fragment_metric": True,
        "host_scope": "Measured Ubuntu VMware CPython controller core, serial composition with device model",
        "statistics": "Median paired block ratios within each process, then median of seven process centers",
        "confidence_intervals": "5000 paired process bootstrap samples, conditional on fixed device model",
        "aggregation_note": "Products hold within paired measurements. Medians of separate ratios need not multiply exactly.",
        "figure_inches": [7.4, 6.0],
        "dpi": 600,
        "color_limits": [0.7, 1.85],
        "new_measurements": False,
        "script_sha256": sha(Path(__file__)),
    }
    output.mkdir()
    dump(output / "figure-contract.json", contract)
    manifest = json.loads((study / "delivery-manifest.json").read_text())
    hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    inputs = ["analysis/paired-block-comparisons.csv", "analysis/speedup-summary.csv", "traces.json", "analysis/validation.json"]
    for name in inputs:
        if sha(study / name) != hashes[name]:
            raise ValueError("Source study artifact changed " + name)
    traces = {item["name"]: item for item in json.loads((study / "traces.json").read_text())}
    paired = read_csv(study / "analysis/paired-block-comparisons.csv")
    previous = {item["name"]: item for item in read_csv(study / "analysis/speedup-summary.csv")}
    expected = {(int(row["replicate"]), int(row["block"]), row["name"]): row for row in paired}
    if len(expected) != 7 * 31 * 12:
        raise ValueError("Paired block coverage")
    process_values = defaultdict(list)
    for replicate in range(7):
        directory = study / "workers" / f"replicate-{replicate:02d}"
        receipt = json.loads((directory / "execution.json").read_text())
        if receipt["status"] != "passed" or sha(directory / "measurements.csv") != receipt["measurements_sha256"]:
            raise ValueError("Original host measurement changed")
        groups = defaultdict(dict)
        for row in read_csv(directory / "measurements.csv"):
            groups[(int(row["block"]), row["name"])][row["variant"]] = row
        for (block, name), methods in groups.items():
            trace = traces[name]
            times = {
                variant: trace["formal_ticks"][variant] / trace["tick_hz"] * 1e9 + float(row["control_wall_ns_per_32_tasks"])
                for variant, row in methods.items()
            }
            one = times["fixed"] / times["new_1pct"]
            twenty = times["fixed"] / times["new_20pct"]
            incremental = times["new_1pct"] / times["new_20pct"]
            old = expected[(replicate, block, name)]
            if abs(twenty - float(old["new20_vs_fixed_serial"])) > 1e-12:
                raise ValueError("Common baseline reconstruction")
            if abs(incremental - float(old["new20_vs_1pct_serial"])) > 1e-12:
                raise ValueError("Incremental ratio reconstruction")
            if abs(one * incremental - twenty) > 1e-12:
                raise ValueError("Same-measurement speedup identity")
            process_values[(replicate, name)].append((one, twenty, incremental))
    process_rows = []
    for (replicate, name), values in process_values.items():
        if len(values) != 31:
            raise ValueError("Process block coverage")
        process_rows.append({
            "replicate": replicate, "name": name,
            "batch": traces[name]["batch"], "context": traces[name]["context"],
            "host_included_1pct": statistics.median(row[0] for row in values),
            "host_included_20pct": statistics.median(row[1] for row in values),
            "incremental_20_over_1": statistics.median(row[2] for row in values),
        })
    bootstrap = np.random.default_rng(20261104).integers(0, 7, size=(5000, 7))
    records = []
    for batch in [4, 8, 16, 32]:
        for context in [128, 512, 1024]:
            name = f"b{batch}-c{context}"
            trace = traces[name]
            record = {
                "batch": batch, "context": context, "name": name,
                "device_only_1pct": trace["formal_ticks"]["fixed"] / trace["formal_ticks"]["new_1pct"],
                "device_only_20pct": trace["formal_ticks"]["fixed"] / trace["formal_ticks"]["new_20pct"],
            }
            selected = sorted([row for row in process_rows if row["name"] == name], key=lambda row: row["replicate"])
            if len(selected) != 7:
                raise ValueError("Seven process centers required")
            for metric in ["host_included_1pct", "host_included_20pct", "incremental_20_over_1"]:
                add_estimate(record, metric, [row[metric] for row in selected], bootstrap)
            if abs(record["host_included_20pct"] - float(previous[name]["new20_vs_fixed_serial"])) > 1e-12:
                raise ValueError("Published 20% statistic changed")
            if abs(record["incremental_20_over_1"] - float(previous[name]["new20_vs_1pct_serial"])) > 1e-12:
                raise ValueError("Published incremental statistic changed")
            records.append(record)
    write_csv(output / "same-baseline-data.csv", records)
    write_csv(output / "process-comparisons.csv", process_rows)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), layout="constrained")
    panels = [
        ("a", "device_only_1pct", "Tolerance 1%\nDevice timing model only", 2),
        ("b", "device_only_20pct", "Tolerance 20%\nDevice timing model only", 2),
        ("c", "host_included_1pct", "Tolerance 1%\nDevice + measured host control (serial estimate)", 3),
        ("d", "host_included_20pct", "Tolerance 20%\nDevice + measured host control (serial estimate)", 3),
    ]
    for axis, (label, metric, title, digits) in zip(axes.flat, panels):
        matrix = np.array([
            [next(row[metric] for row in records if row["batch"] == batch and row["context"] == context)
             for context in [128, 512, 1024]]
            for batch in [4, 8, 16, 32]
        ])
        if matrix.min() < 0.7 or matrix.max() > 1.85:
            raise ValueError("Review shared color limits")
        colored = axis.imshow(matrix, cmap="Blues", vmin=0.7, vmax=1.85, aspect="auto", interpolation="nearest")
        axis.set(
            xticks=range(3), xticklabels=[128, 512, 1024],
            yticks=range(4), yticklabels=[4, 8, 16, 32],
            xlabel="Logical context (tokens)", ylabel="Batch",
        )
        axis.set_title(title, fontsize=8)
        axis.text(-0.08, 1.03, label, transform=axis.transAxes, fontweight="bold", fontsize=9)
        for i in range(4):
            for j in range(3):
                value = matrix[i, j]
                axis.text(
                    j, i, f"{value:.{digits}f}x", ha="center", va="center",
                    fontsize=8, color="white" if colored.norm(value) > 0.55 else "#252525",
                )
    colorbar = figure.colorbar(colored, ax=list(axes.flat), fraction=0.035, pad=0.025)
    colorbar.set_label("Fixed-policy time / method time")
    colorbar.set_ticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    figure.suptitle(
        "Identical fixed-policy baseline within each row\nCapacity 1024, prediction bias -99%, R32, seed 7",
        fontsize=10,
    )
    figure.canvas.draw()
    exports = []
    for extension in ["png", "pdf", "svg"]:
        path = output / ("thresholds-common-baseline." + extension)
        figure.savefig(path, dpi=600)
        exports.append({"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
    plt.close(figure)
    dump(output / "exports.json", exports)
    result = {
        "status": "passed", "at": stamp(),
        "paired_blocks_verified": len(expected),
        "source_host_processes": 7, "points": 12,
        "same_baseline_within_each_timing_row": True,
        "previous_statistics_reproduced": True,
        "no_new_simulator_or_CPU_measurements": True,
        "source_study": str(study),
        "source_sha256": {name: sha(study / name) for name in inputs},
        "data_sha256": sha(output / "same-baseline-data.csv"),
        "upper_left": records[0],
    }
    dump(output / "validation.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
