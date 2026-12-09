#!/usr/bin/env python3
"""Run and compare a native gem5/PIM fixed-placement ingress pair."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_logged import sha256


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "configs/experiments/ablation_iccd_20261117.json"
GEM5 = ROOT / "vendor/gem5-pim/build/X86/gem5.opt"
CASE_NAMES = ("fixed-dla", "fixed-atu")
PREP = ("as.input", "av.input", "kv.k.index", "kv.v.index")
NATIVE = {
    "as.kernel", "av.kernel", "as.readback", "av.readback",
    "kv.k.rmw_read", "kv.v.rmw_read", "kv.k.write", "kv.v.write",
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def verify_binary():
    evidence = read_json(ROOT / "reports/integration-current.json")
    if not (evidence["integrated_nonzero_gemv_passed"] and
            evidence["resident_nonuniform_gemv_passed"]):
        raise ValueError("Existing native integration checks are incomplete")
    if sha256(GEM5) != evidence["gem5_sha256"]:
        raise ValueError("Existing gem5 binary changed")
    for name, expected in evidence.get("bridge_sha256", {}).items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Native bridge source changed: {name}")


def run_pair(study, plan_path, plan, timeout):
    verify_binary()
    dataset = study / "ingress"
    dataset.mkdir(exist_ok=False)
    weights = ROOT / plan["weights_dir"]
    hardware = ROOT / plan["hardware"]
    common = [
        "--root-dir", str(ROOT), "--model", plan["model"], "--hardware", str(hardware),
        "--mode", "paise", "--weights-dir", str(weights), "--offload-policy", "as_av",
        "--input-length", str(plan["input_length"]), "--output-length", str(plan["output_length"]),
        "--pim-kv-capacity", str(plan["kv_capacity"]), "--batch-size", str(plan["batch"]),
        "--seed", str(plan["seed"]),
    ]
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
    for label, script in zip(CASE_NAMES, ("m1.py", "atu_ablation.py"), strict=True):
        target = dataset / label
        target.mkdir()
        if "model_layers" in plan:
            script = "atu_ablation.py"
        command = [
            str(GEM5), "--outdir=" + str(target / "m5out"), str(ROOT / "configs/gem5" / script),
            *common, "--output-dir", str(target),
        ]
        if "model_layers" in plan:
            command.extend(("--probe-layers", str(plan["model_layers"])))
        if label == "fixed-atu":
            command.extend(("--atu-parameters", str(plan_path)))
        logged = [
            sys.executable, "-B", str(ROOT / "scripts/run_logged.py"), "--label", "iccd-" + label,
            "--timeout", str(timeout), "--seed", str(plan["seed"]), "--config", str(plan_path),
            "--", *command,
        ]
        print("START", label, flush=True)
        with (target / "launcher.log").open("x") as log:
            process = subprocess.run(logged, cwd=ROOT, env=environment,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        write_json(target / "execution.json", dict(argv=command, exit_code=process.returncode,
                   configuration_sha256=sha256(plan_path), hardware_sha256=sha256(hardware)))
        if process.returncode or not (target / "result.json").is_file():
            raise RuntimeError(f"Native arm {label} failed, inspect {target / 'launcher.log'}")
        print("FINISHED", label, flush=True)


def inspect_case(path, plan):
    result = read_json(path / "result.json")
    expected = {
        "batch": plan["batch"], "input_length": plan["input_length"],
        "output_length": plan["output_length"], "seed": plan["seed"],
        "pim_kv_capacity": plan["kv_capacity"],
    }
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError(f"Workload differs in {path}")
    if "model_layers" in plan and result["model"]["layers"] != plan["model_layers"]:
        raise ValueError(f"Probe layer count differs in {path}")
    if result["hardware"] != read_json(ROOT / plan["hardware"]):
        raise ValueError(f"Hardware differs in {path}")
    with (path / "operators.csv").open(newline="") as handle:
        decode = [row for row in csv.DictReader(handle) if row["phase"] == "decode"]
    timing = result["timing"]
    ticks = Counter()
    for row in decode:
        ticks[row["name"]] += int(row["duration_ticks"])
    total = timing["simulated_ticks"]
    if total != sum(ticks.values()):
        raise ValueError(f"Decode timeline does not close in {path}")
    divisor = timing["tick_hz"] / 1000
    count = plan["batch"] * plan["output_length"]
    parts = Counter()
    for row in decode:
        name = row["name"]
        category = ("fused" if name in ("as.output", "av.output", "kv.k.merge", "kv.v.merge")
                    else row["category"])
        parts[category] += int(row["duration_ticks"])
    entry = dict(
        case=path.name, decode_ms=total / divisor,
        step_ms=total / divisor / plan["output_length"],
        amortized_token_ms=total / divisor / count,
        throughput_tokens_s=count * timing["tick_hz"] / total,
        preparation_ms={name: ticks[name] / divisor for name in PREP},
        components_ms={name: duration/divisor for name, duration in parts.items()},
        physical_pim_calls=sum(row["name"] in ("as.kernel", "av.kernel") for row in decode),
        source_sha256={name: sha256(path / name) for name in
                       ("result.json", "operators.csv", "numerical.npz", "execution.json")},
    )
    return result, decode, entry


def traffic_signature(rows):
    return [tuple(row.get(key, "") for key in
                  ("token", "layer", "name", "read_bytes", "write_bytes", "input_upload_bytes"))
            for row in rows if row["name"] in NATIVE]


def summarize(study, plan):
    pairs = [study / "ingress" / label for label in CASE_NAMES]
    software, hardware = (inspect_case(path, plan) for path in pairs)
    result_dla, events_dla, dla = software
    result_atu, events_atu, atu = hardware
    expected_calls = result_dla["model"]["layers"] * plan["output_length"] * 2
    if {dla["physical_pim_calls"], atu["physical_pim_calls"]} != {expected_calls}:
        raise ValueError("Fixed placement did not execute both attention kernels")
    if result_dla["weights_sha256"] != result_atu["weights_sha256"]:
        raise ValueError("Checkpoint changed")
    if traffic_signature(events_dla) != traffic_signature(events_atu):
        raise ValueError("Physical PIM traffic differs between the fixed-placement pair")
    with np.load(pairs[0] / "numerical.npz", allow_pickle=False) as left, \
         np.load(pairs[1] / "numerical.npz", allow_pickle=False) as right:
        equality = {key: left[key].tobytes() == right[key].tobytes()
                    for key in ("prompt", "tokens", "logits", "hidden", "k", "v")}
    if not all(equality.values()):
        raise ValueError(f"Numerical outputs changed: {equality}")
    ingress = {row["case"]: sum(row["preparation_ms"][name] for name in PREP[:2])
               for row in (dla, atu)}
    report = dict(
        status="validated_native_fixed_placement_pair",
        workload={key: plan[key] for key in ("model", "batch", "input_length",
                 "output_length", "seed", "kv_capacity")},
        executed_layers=result_dla["model"]["layers"],
        bitwise_equal=equality, physical_pim_traffic_equal=True, results=[dla, atu],
        query_prepare_ms=ingress,
        atu_over_dla_decode=atu["decode_ms"] / dla["decode_ms"],
        atu_over_dla_query_prepare=ingress["fixed-atu"] / ingress["fixed-dla"],
        scope=(
            "New gem5/PIMSimulator service for every native PIM call. ATU "
            "preparation is a request-pipeline model. Input upload remains "
            "inside the PIM kernel interval; query preparation alone is "
            "not the manuscript's normalized ingress time."
        ),
    )
    target = study / "ingress-summary.json"
    write_json(target, report)
    print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--timeout", type=int, default=2400)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--layer-probe", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    if study == ROOT / "results" or not study.is_relative_to(ROOT / "results"):
        parser.error("Use a study directory under the project results directory")
    study.mkdir(parents=False, exist_ok=True)
    frozen = study / "ingress-plan.json"
    if args.report:
        summarize(study, read_json(frozen))
    else:
        plan = read_json(args.plan)
        if args.layer_probe:
            plan.update(model_layers=1, output_length=2)
            plan["scope"] = "Native two-step ingress probe using GPT-2 layer 0"
        write_json(frozen, plan)
        run_pair(study, frozen, plan, args.timeout)
        summarize(study, plan)


if __name__ == "__main__":
    main()
