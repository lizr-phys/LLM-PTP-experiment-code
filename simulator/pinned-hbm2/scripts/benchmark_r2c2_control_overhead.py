#!/usr/bin/env python3
"""Measure host control overhead on the original qualified attention traces."""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import random
import re
import resource
import subprocess
import sys
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_matched import OnlineController

OPS = ("AS", "AV")
VARIANTS = ("fixed", "online", "new_1pct", "new_20pct")
ORIGINAL = ROOT / "results/r2c2-closedloop-v4-20261030"
PYTHON = Path("/home/lizr/software/venvs/research-base/bin/python")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def construct(trace, variant):
    if variant in ("fixed", "online"):
        return {op: EMAFeedback(0.8, 8) for op in OPS}
    epsilon = 0.01 if variant == "new_1pct" else 0.2
    return OnlineController(trace["prediction"], trace["gpu"], "probe_freeze", epsilon)


def drive_legacy(trace, feedback, update):
    prediction = trace["prediction"]
    gpu = trace["gpu"]
    for measurements in trace["steps"]:
        resources = {}
        for op in OPS:
            resources[op] = "pim" if feedback[op].eta * prediction[op] < gpu[op] else "gpu"
        for op, actual in measurements:
            if resources[op] == "pim" and update:
                feedback[op].observe(actual, prediction[op])


def drive_new(trace, controller, unused):
    for step, measurements in enumerate(trace["steps"], 1):
        resources = controller.choose()
        for op, actual in measurements:
            controller.observe(op, resources[op], actual, step)


def state_signature(state, variant):
    if variant in ("fixed", "online"):
        return {
            op: [item.eta, item.observations, item.updates]
            for op, item in state.items()
        }
    return {
        op: [
            item.feedback.eta, item.feedback.observations, item.feedback.updates,
            state.frozen[op], state.pending[op],
        ]
        for op, item in state.states.items()
    }


def qualify(trace, rows, variant):
    state = construct(trace, variant)
    decisions = 0
    for index, measurements in enumerate(trace["steps"], 1):
        if variant in ("fixed", "online"):
            choice = {
                op: "pim" if state[op].eta * trace["prediction"][op] < trace["gpu"][op] else "gpu"
                for op in OPS
            }
        else:
            choice = state.choose()
        current = [row for row in rows if int(row["step"]) == index]
        for row in current:
            op = row["operator"]
            if choice[op] != row["resource"]:
                raise ValueError(f"Actual trace differs for {trace['name']} {variant} step {index} {op}")
            if variant == "online" and abs(state[op].eta - float(row["eta_before"])) > 1e-10:
                raise ValueError("Legacy controller initial state mismatch")
            decisions += 1
        for op, actual in measurements:
            if variant in ("fixed", "online"):
                if choice[op] == "pim" and variant == "online":
                    state[op].observe(actual, trace["prediction"][op])
            else:
                state.observe(op, choice[op], actual, index)
        if variant == "online":
            for row in current:
                if abs(state[row["operator"]].eta - float(row["eta_after"])) > 1e-10:
                    raise ValueError("Legacy controller updated state mismatch")
    measured_path = construct(trace, variant)
    drive = drive_legacy if variant in ("fixed", "online") else drive_new
    drive(trace, measured_path, variant == "online")
    if state_signature(state, variant) != state_signature(measured_path, variant):
        raise ValueError("Timed driver differs from qualifying driver")
    calls = sum(item.observations for item in state.values()) if variant in ("fixed", "online") else state.calls
    return {
        "decisions": decisions,
        "feedback_calls": calls,
        "signature": state_signature(state, variant),
    }


def prepare(output):
    if output.exists() or not output.is_relative_to(ROOT / "results"):
        raise ValueError("Fresh project results directory required")
    from plot_r2c2_same_baseline_new_scheduler import verified_source
    before = json.loads((ROOT / "results/r2c2-matched-20261104/provenance-before.json").read_text())
    for name, expected in before["original_runtime_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Original physical runtime changed " + name)
    traces = []
    evidence = []
    qualification = []
    for batch in (4, 8, 16, 32):
        for context in (128, 512, 1024):
            stem = f"scale-b{batch}-c{context}-s7-l80-e-99-"
            fixed_directory = ORIGINAL / "cases" / (stem + "fixed")
            online_directory = ORIGINAL / "cases" / (stem + "online")
            fixed, fixed_rows, fixed_manifest = verified_source(fixed_directory, batch, context, "fixed")
            online, online_rows, online_manifest = verified_source(online_directory, batch, context, "online")
            evidence.extend([fixed_manifest, online_manifest])
            for key in ("input_sha256", "reference_sha256", "hardware_sha256", "tick_hz"):
                if fixed[key] != online[key]:
                    raise ValueError("Original comparison differs in " + key)
            first = {op: next(row for row in online_rows if row["operator"] == op) for op in OPS}
            trace = {
                "name": f"b{batch}-c{context}",
                "batch": batch,
                "context": context,
                "prediction": {op: float(row["predicted_ticks"]) for op, row in first.items()},
                "gpu": {op: float(row["gpu_cost_ticks"]) for op, row in first.items()},
                "steps": [
                    [[row["operator"], int(row["actual_ticks"])] for row in online_rows if int(row["step"]) == step]
                    for step in range(1, 33)
                ],
                "formal_ticks": {variant: fixed["formal_ticks"] if variant == "fixed" else online["formal_ticks"] for variant in VARIANTS},
                "total_ticks": {},
                "tick_hz": online["tick_hz"],
            }
            for variant in VARIANTS:
                rows = fixed_rows if variant == "fixed" else online_rows
                trial = dict(trace)
                trial["steps"] = [
                    [[row["operator"], int(row["actual_ticks"])] for row in rows if int(row["step"]) == step]
                    for step in range(1, 33)
                ]
                verified = qualify(trial, rows, variant)
                qualification.append({"name": trace["name"], "variant": variant, **verified})
                directory = fixed_directory if variant == "fixed" else online_directory
                stats = (directory / "m5out/stats.txt").read_text()
                trace["total_ticks"][variant] = int(re.findall(r"^finalTick\s+(\d+)", stats, re.M)[-1])
            trace["fixed_steps"] = [
                [[row["operator"], int(row["actual_ticks"])] for row in fixed_rows if int(row["step"]) == step]
                for step in range(1, 33)
            ]
            traces.append(trace)
    plan = {
        "registered_at": stamp(),
        "purpose": "Measure actual host implementation cost and test whether relaxed stopping adds net speedup",
        "grid": {"batch": [4, 8, 16, 32], "context": [128, 512, 1024]},
        "capacity": 1024, "bias": -0.99, "seed": 7, "normal_tasks": 32,
        "lambda": 0.8, "window": 8, "hold": 8,
        "variants": list(VARIANTS),
        "process_replicates": 7,
        "paired_blocks_per_process": 31,
        "controller_repetitions_per_batch": 128,
        "warmup_repetitions": 20,
        "random_seed": 20261104,
        "cpu_affinity": max(os.sched_getaffinity(0)),
        "parallel_benchmark_processes": 1,
        "gc": "enabled, normal interpreter settings",
        "clocks": ["perf_counter_ns wall time", "thread_time_ns CPU time"],
        "primary_host_metric": "Whole 32-task selection and feedback loop, constructor timed separately",
        "excluded_from_timed_regions": ["source parsing", "verification", "simulator execution", "logging", "result formatting"],
        "primary_composite": "Serial host-controlled scenario: simulated formal ticks / Hz + measured control loop ns",
        "full_period_composite": "Simulated complete source run ticks / Hz + measured controller construction and control loop ns",
        "new_independent_device_simulations": 0,
        "new_host_controller_measurements": True,
        "object_lifetime": "Constructors and control loops timed separately, destruction outside both regions with weak-reference checks",
        "critical_path_assumption": "One host-controlled batch, no overlap of measured control work with the next selected device task",
        "hardware_scope": "Actual Ubuntu VMware CPU and CPython implementation, not calibrated target GPU controller",
        "statistics": "Paired process-level medians, seven fresh processes; bootstrap processes, not workload generalization",
        "all_registered_points_reported": True,
    }
    runtime_names = [
        "src/paise/r2c2_feedback.py", "src/paise/r2c2_epsilon.py",
        "src/paise/r2c2_matched.py", "src/paise/r2c2_closedloop.py",
        "scripts/plot_r2c2_same_baseline_new_scheduler.py",
        str(Path(__file__).resolve().relative_to(ROOT)),
    ]
    output.mkdir()
    (output / "workers").mkdir()
    dump(output / "plan.json", plan)
    dump(output / "traces.json", traces)
    dump(output / "qualification.json", {
        "status": "passed", "qualified_variants": len(qualification),
        "verified_decisions": sum(item["decisions"] for item in qualification),
        "items": qualification,
    })
    dump(output / "evidence-manifest.json", evidence)
    dump(output / "runtime.json", {name: sha(ROOT / name) for name in runtime_names})
    dump(output / "provenance-before.json", {
        "at": stamp(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "python": sys.version,
        "platform": platform.platform(),
        "lscpu": subprocess.check_output(["lscpu"], text=True),
        "original_runtime_sha256": before["original_runtime_sha256"],
        "trace_sha256": sha(output / "traces.json"),
        "clock_perf": vars(time.get_clock_info("perf_counter")),
        "clock_thread": vars(time.get_clock_info("thread_time")),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    })
    print(json.dumps({"prepared": str(output), "plan": plan}), flush=True)


def worker(output, replicate):
    plan = json.loads((output / "plan.json").read_text())
    before = json.loads((output / "provenance-before.json").read_text())
    if sha(output / "traces.json") != before["trace_sha256"]:
        raise ValueError("Trace cache changed")
    for name, expected in json.loads((output / "runtime.json").read_text()).items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen benchmark runtime changed")
    os.sched_setaffinity(0, {plan["cpu_affinity"]})
    gc.enable()
    traces = json.loads((output / "traces.json").read_text())
    expected = {
        (item["name"], item["variant"]): item["signature"]
        for item in json.loads((output / "qualification.json").read_text())["items"]
    }
    seed = plan["random_seed"] + replicate
    rng = random.Random(seed)
    repeats = plan["controller_repetitions_per_batch"]
    directory = output / "workers" / f"replicate-{replicate:02d}"
    directory.mkdir()
    started = stamp()
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    for trace in traces:
        for variant in VARIANTS:
            trial = dict(trace)
            if variant == "fixed":
                trial["steps"] = trace["fixed_steps"]
            drive = drive_legacy if variant in ("fixed", "online") else drive_new
            for _ in range(plan["warmup_repetitions"]):
                state = construct(trial, variant)
                drive(trial, state, variant == "online")
    del state
    fields = [
        "replicate", "block", "order", "name", "batch", "context", "variant", "repetitions",
        "setup_wall_ns_per_controller", "setup_cpu_ns_per_controller",
        "control_wall_ns_per_32_tasks", "control_cpu_ns_per_32_tasks",
        "setup_batch_wall_ns", "control_batch_wall_ns",
    ]
    observations = 0
    with (directory / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for block in range(plan["paired_blocks_per_process"]):
            geometry_order = list(traces)
            rng.shuffle(geometry_order)
            order = 0
            for trace in geometry_order:
                methods = list(VARIANTS)
                rng.shuffle(methods)
                for variant in methods:
                    trial = dict(trace)
                    if variant == "fixed":
                        trial["steps"] = trace["fixed_steps"]
                    drive = drive_legacy if variant in ("fixed", "online") else drive_new
                    wall_start = time.perf_counter_ns()
                    cpu_start = time.thread_time_ns()
                    states = [construct(trial, variant) for _ in range(repeats)]
                    setup_cpu = time.thread_time_ns() - cpu_start
                    setup_wall = time.perf_counter_ns() - wall_start
                    wall_start = time.perf_counter_ns()
                    cpu_start = time.thread_time_ns()
                    for state in states:
                        drive(trial, state, variant == "online")
                    control_cpu = time.thread_time_ns() - cpu_start
                    control_wall = time.perf_counter_ns() - wall_start
                    for state in (states[0], states[-1]):
                        if state_signature(state, variant) != expected[(trace["name"], variant)]:
                            raise ValueError("Timed controller state mismatch")
                    writer.writerow({
                        "replicate": replicate, "block": block, "order": order,
                        "name": trace["name"], "batch": trace["batch"], "context": trace["context"],
                        "variant": variant, "repetitions": repeats,
                        "setup_wall_ns_per_controller": setup_wall / repeats,
                        "setup_cpu_ns_per_controller": setup_cpu / repeats,
                        "control_wall_ns_per_32_tasks": control_wall / repeats,
                        "control_cpu_ns_per_32_tasks": control_cpu / repeats,
                        "setup_batch_wall_ns": setup_wall, "control_batch_wall_ns": control_wall,
                    })
                    first_state = weakref.ref(states[0]['AS'] if variant in ('fixed', 'online') else states[0])
                    last_state = weakref.ref(states[-1]['AS'] if variant in ('fixed', 'online') else states[-1])
                    del states, state
                    if first_state() is not None or last_state() is not None:
                        raise ValueError("Controller lifetime crosses a timed batch")
                    observations += 1
                    order += 1
            stream.flush()
            dump(directory / "progress.json", {"block": block + 1, "planned_blocks": plan["paired_blocks_per_process"], "measurements": observations})
            if (block + 1) % 5 == 0:
                print("BLOCK_COMPLETE", replicate, block + 1, flush=True)
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    dump(directory / "execution.json", {
        "status": "passed", "started_at": started, "ended_at": stamp(),
        "pid": os.getpid(), "replicate": replicate, "seed": seed,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "gc_enabled": gc.isenabled(),
        "gc_statistics": gc.get_stats(), "measurements": observations,
        "voluntary_context_switches": usage_after.ru_nvcsw - usage_before.ru_nvcsw,
        "involuntary_context_switches": usage_after.ru_nivcsw - usage_before.ru_nivcsw,
        "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
        "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
        "measurements_sha256": sha(directory / "measurements.csv"),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    })
    print("WORKER_COMPLETE", replicate, observations, flush=True)


def run(output):
    plan = json.loads((output / "plan.json").read_text())
    before = json.loads((output / "provenance-before.json").read_text())
    runtime = json.loads((output / "runtime.json").read_text())
    for name, expected in {**before["original_runtime_sha256"], **runtime}.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen source changed " + name)
    receipts = []
    for replicate in range(plan["process_replicates"]):
        command = [str(PYTHON), "-B", str(Path(__file__)), "--output", str(output), "--stage", "worker", "--replicate", str(replicate)]
        log_path = output / "workers" / f"replicate-{replicate:02d}.log"
        environment = {
            **os.environ, "PYTHONHASHSEED": str(plan["random_seed"] + replicate),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        }
        with log_path.open("wb") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment)
        receipt = {"replicate": replicate, "argv": command, "exit_code": result.returncode, "log": str(log_path)}
        receipts.append(receipt)
        dump(output / "collector.json", {
            "status": "running" if result.returncode == 0 else "failed",
            "completed_processes": sum(item["exit_code"] == 0 for item in receipts),
            "planned_processes": plan["process_replicates"], "receipts": receipts, "at": stamp(),
        })
        if result.returncode:
            raise RuntimeError("Benchmark process failed, retain " + str(log_path))
    dump(output / "collector.json", {
        "status": "passed", "completed_processes": len(receipts),
        "planned_processes": plan["process_replicates"], "receipts": receipts, "at": stamp(),
    })
    print("CAMPAIGN_COMPLETE", len(receipts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "worker"), required=True)
    parser.add_argument("--replicate", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "prepare":
        prepare(output)
    elif not output.is_relative_to(ROOT / "results"):
        raise ValueError("Project result scope required")
    elif args.stage == "worker":
        worker(output, args.replicate)
    else:
        run(output)
