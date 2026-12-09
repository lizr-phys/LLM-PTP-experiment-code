"""Collect missing native samples and replay fixed-R32 workloads on Ubuntu."""

from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


OUT = Path(__file__).resolve().parent
STUDIES = OUT.parent
NATIVE = STUDIES / "scheduling-native-20261123-7pudSb"
PROFILER = STUDIES / "scheduling-scale-20261122-3B8ksf/native-profile.py"
STEPS = 32
TRAIN_SEED, HOLDOUT_SEED = 62024, 88731
NEW_SHAPES = {
    ("gpt2_small", 4, 128): (256, 1024),
    ("gpt2_small", 8, 128): (256, 1024),
    ("gpt2_small", 16, 128): (256, 1024),
    ("llama2_7b", 2, 1024): (1280, 2048),
    ("llama2_7b", 8, 256): (256, 512),
}
EXPECTED = set(NEW_SHAPES) | {
    ("gpt2_small", 4, 480), ("gpt2_small", 8, 480), ("gpt2_small", 16, 480),
    ("llama2_7b", 2, 256), ("llama2_7b", 8, 1024),
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sample(job):
    (model, batch, context), capacities, seed = job
    stem = f"{model}-b{batch}-c{context}-seed{seed}"
    folder = OUT / "samples" / stem
    command = [sys.executable, str(PROFILER), "--model", model, "--seed", str(seed),
               "--samples", "2", "--output", str(folder)]
    for cap in capacities:
        command.extend(("--shape", f"{batch}:{context}:{cap}"))
    receipt = OUT / "samples" / f"{stem}.json"
    if receipt.is_file() and json.loads(receipt.read_text())["exit_code"] == 0:
        print(f"REUSE {stem}", flush=True)
        return job, folder, 0
    if folder.exists():
        raise FileExistsError(f"Check previous partial sample before retry: {folder}")
    print(f"START {stem}", flush=True)
    with (receipt.with_suffix(".log")).open("x") as log:
        done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    receipt.write_text(json.dumps({"command": command, "exit_code": done.returncode}, indent=2) + "\n")
    print(f"EXIT {done.returncode} {stem}", flush=True)
    return job, folder, done.returncode


def main():
    sys.path.insert(0, str(NATIVE))
    reference_path = NATIVE / "evaluate-guarded-menu.py"
    boundary_path = NATIVE / "audit-request-boundary.py"
    reference = load("scalability_reference", reference_path)
    boundary = load("scalability_request_boundary", boundary_path)
    hardware = reference.Hardware(reference.HARDWARE)
    hardware.dla_model = None  # Match the existing guarded replay configuration.
    planner = reference.load_planner()
    cases = {}
    for model in ("gpt", "llama"):
        for shape, prior, tape in reference.gather(model):
            if shape in EXPECTED - NEW_SHAPES.keys():
                cases[shape] = (prior, tape, "archived_native_samples")

    (OUT / "samples").mkdir(exist_ok=True)
    jobs = [(shape, caps, seed) for shape, caps in NEW_SHAPES.items()
            for seed in (TRAIN_SEED, HOLDOUT_SEED)]
    new_samples = {}
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for (shape, caps, seed), folder, code in pool.map(sample, jobs):
            if code:
                failures.append((shape, seed, code))
                continue
            readings = reference.read_profiles(folder)[shape]
            if tuple(sorted(readings)) != caps or {v["seed"] for v in readings.values()} != {seed}:
                raise ValueError(f"Unexpected native sample metadata: {folder}")
            new_samples[shape, seed] = readings

    for shape in NEW_SHAPES:
        if all((shape, seed) in new_samples for seed in (TRAIN_SEED, HOLDOUT_SEED)):
            prior, tape = (new_samples[shape, seed] for seed in (TRAIN_SEED, HOLDOUT_SEED))
            if any(prior[cap]["input_sha256"] == tape[cap]["input_sha256"] for cap in prior):
                raise ValueError(f"Non-independent inputs for {shape}")
            cases[shape] = (prior, tape, "new_native_samples")

    rows = []
    for shape, (prior, tape, origin) in sorted(cases.items()):
        row = reference.paired_case(planner, hardware, shape, prior, tape, STEPS)
        prefill = boundary.common_prompt(*shape, "recorded_graph")["total_ticks"]
        row.update(source=origin, reference_capacity=max(prior),
                   profiled_capacities="/".join(map(str, sorted(tape))), shared_prefill_ticks=prefill,
                   paise_request_ticks=row["paise_ticks"] + prefill,
                   guarded_request_ticks=row["guarded_ticks"] + prefill)
        rows.append(row)
        print("REPLAY", *shape, f"{row['paise_request_ticks'] / row['guarded_request_ticks']:.8f}x", flush=True)

    with (OUT / "paired-scalability.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    project = NATIVE.parents[1]
    checks = [PROFILER, reference_path, boundary_path, NATIVE / "guarded_cost.py",
              NATIVE / "guarded_dispatch.py", reference.HARDWARE]
    provenance = {
        "steps": STEPS, "tick_hz": hardware.tick_hz,
        "git_head": subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(project), "status", "--porcelain=v1", "-uno"], text=True).splitlines(),
        "reference_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in checks},
        "python": sys.version, "successful_cells": len(rows), "missing_shapes": sorted(EXPECTED - cases.keys()),
        "probe_failures": failures,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if failures or EXPECTED != cases.keys():
        sys.exit(1)


if __name__ == "__main__":
    main()
