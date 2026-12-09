#!/usr/bin/env python3
"""Measure selective native PIM result reads for the first two captured decode steps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_paired_atu_profiles import LIBRARY, PIM, PROBE, ROOT, make_fixture, source_manifest
from run_atu_stream_probe import collect, digest, read_json, write_json
from paise.active_output import AttentionOutput
from paise.hardware import Hardware


CASES = (
    ("dla-full", "dla", False),
    ("dla-active", "dla", True),
    ("atu-full", "stream-compact", False),
    ("atu-active", "stream-compact", True),
)


def compile_probe(work):
    binary = work / "atu-stream-probe"
    command = ["/usr/bin/g++", "-std=c++14", "-O2", "-I", str(ROOT / "src/pim"),
               "-I", str(PIM / "src"), "-I", str(PIM / "lib"), str(PROBE),
               str(LIBRARY), "-lpthread",
               "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi",
               "-o", str(binary)]
    write_json(work / "build.json", dict(argv=command, cwd=str(ROOT)))
    with (work / "compile.log").open("x") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                       timeout=75, check=True)
    return binary


def run_case(work, binary, case, operation_records):
    name, mode, active = case
    folder = work / name
    folder.mkdir()
    command = [str(binary), str(ROOT), str(work / "fixture"), str(folder), mode, "linked"]
    if active:
        command.append("active-output")
    if name == "forward-active":
        command.append("forward")
    log = folder / "stdout.log"
    start = time.monotonic()
    with log.open("x") as stream:
        proc = subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT,
                              timeout=480)
    write_json(folder / "execution.json", dict(argv=command, exit_code=proc.returncode,
                                              wall_seconds=time.monotonic() - start))
    proc.check_returncode()
    events, _ = collect(log, operation_records)
    for line in log.read_text().splitlines():
        parts = line.split()
        if parts and parts[0] in ("OUTPUT_WORDS", "HOST_LINK", "INGRESS_READY"):
            key = int(parts[1]), parts[2]
            field = {"OUTPUT_WORDS": "output_words", "HOST_LINK": "link_return_cycles",
                     "INGRESS_READY": "link_ready_cycles"}[parts[0]]
            if field in events[key]:
                raise ValueError("Duplicate physical output statistic")
            events[key][field] = int(parts[3])
        if parts and parts[0] == "FORWARD":
            key = int(parts[1]), parts[2]
            labels = ("templates_staged", "template_reads", "raw_words_bypassed", "zero_words_forwarded")
            events[key].update(zip(labels, map(int, parts[3:]), strict=True))
    return name, events


def gpu_attention_times(source):
    with (source / "operators.csv").open(newline="") as file:
        return {(int(row["token"]), row["name"]): int(row["duration_ticks"])
                for row in csv.DictReader(file)
                if row["phase"] == "decode" and row["layer"] == "0"
                and row["name"] in ("attention_scores", "attention_values")}


def validate(work, hw, output_plans, operations, expected, cases, gpu):
    records = []
    source_refs = {}
    cycle = hw.pim["cycle_ticks"]
    for name, timings in cases.items():
        active = name.endswith("-active")
        for key, plan in output_plans.items():
            step, op = key
            raw_path = work / name / f"{step}-{op}.bin"
            raw = np.fromfile(raw_path, dtype="<u2")
            event = timings[key]
            full_count = plan.layout.physical_rows
            old_size = full_count * 16
            words = plan.rows.size if active else full_count
            if event["output_words"] != words or raw.size != words * 16:
                raise ValueError(f"Wrong number of physical output reads at {name}/{key}")
            if active:
                if raw.tobytes() != source_refs[key]:
                    raise ValueError("Selected physical rows differ from the full native result")
            else:
                selected = plan.compact(raw)
                if plan.is_value:
                    mask = np.ones(full_count, dtype=np.bool_)
                    mask[plan.rows] = False
                    inactive = raw.reshape(-1, 16)[mask]
                    if np.any(inactive & 0x7fff):
                        raise ValueError("Dropped AV block contains a nonzero partial")
                if key not in source_refs:
                    source_refs[key] = selected.tobytes()
                if selected.tobytes() != source_refs[key]:
                    raise ValueError("DLA and ATU produced different native output")
                raw = selected
            reduction = plan.reduce(raw)
            if reduction.tobytes() != expected[key] or not np.isfinite(reduction).all():
                raise ValueError(f"Packed reduction disagrees with the independent reference at {name}/{key}")
            ref = cases["dla-full"][key]
            for field in ("grf_signature", "grf_writes", "logical_lanes", "barriers"):
                if event[field] != ref[field]:
                    raise ValueError("Query traffic or ordering changed")
            update_kind = "k" if op == "as" else "v"
            for field in ("physical_words",):
                if timings[step, update_kind][field] != cases["dla-full"][step, update_kind][field]:
                    raise ValueError("Physical KV update size changed")
            # Treat the compact mathematical reducer as the common output kernel.
            # Full readback retains dense transfer and must still gather the valid rows.
            if active:
                reduce_ticks = plan.cost(hw).upper_ticks
            else:
                fallback = operations[key]["reduction_ticks"]
                reduce_ticks = fallback
            matched_model_ticks = plan.cost(hw).upper_ticks
            path_ticks = event["cycles"] * cycle + reduce_ticks
            model_ticks = event["cycles"] * cycle + matched_model_ticks
            kv_ticks = timings[step, update_kind]["cycles"] * cycle
            op_name = "attention_scores" if op == "as" else "attention_values"
            records.append(dict(case=name, step=step, context=plan.context, operator=op,
                output_bytes=words * 32, full_possible_bytes=old_size * 2,
                input_upload_bytes=event["grf_writes"] * 32,
                ingress_ready_ticks=(event["prep_cycles"]+event["link_ready_cycles"])*cycle,
                templates_staged=event.get("templates_staged", 0),
                template_reads=event.get("template_reads", 0),
                raw_words_bypassed=event.get("raw_words_bypassed", 0),
                zero_words_forwarded=event.get("zero_words_forwarded", 0),
                prepare_ticks=event["prep_cycles"] * cycle,
                kernel_ticks=event["kernel_cycles"] * cycle,
                controller_readback_ticks=(event["readback_cycles"]-event["link_return_cycles"])*cycle,
                link_return_ticks=event["link_return_cycles"] * cycle,
                reduce_ticks=reduce_ticks, shared_resource_reduce_ticks=matched_model_ticks,
                kv_ticks=kv_ticks, gpu_ticks=None if gpu is None else gpu[step, op_name],
                path_ticks=path_ticks, path_including_kv_ticks=path_ticks + kv_ticks,
                same_gpu_resource_path_including_kv_ticks=model_ticks + kv_ticks,
                output_sha256=digest(raw_path)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--with-direct", action="store_true")
    parser.add_argument("--with-forwarding", action="store_true")
    args = parser.parse_args()
    source, work = args.source.resolve(), args.output.resolve()
    if not work.is_relative_to(ROOT / "results") or work == ROOT / "results":
        parser.error("Use a new output directory below results/")
    work.mkdir()
    plan = read_json(args.plan)
    hw_path = (ROOT / plan["hardware"]).resolve()
    hw = Hardware(hw_path)
    result, trace_files = source_manifest(source, plan, hw_path)
    if result["output_length"] < 2:
        raise ValueError("Two consecutive captured decode steps are required")
    inputs = [Path(__file__), PROBE, LIBRARY, ROOT/"scripts/run_paired_atu_profiles.py",
              ROOT/"scripts/run_atu_stream_probe.py", ROOT/"src/paise/active_output.py",
              ROOT/"src/paise/layout.py", ROOT/"src/paise/hardware.py",
              ROOT/"src/paise/dla_trace.py", hw_path,
              ROOT/hw.pim["device_ini"], ROOT/hw.pim["system_ini"], args.plan.resolve()]
    inputs.append(ROOT / "src/pim/study_memory.h")
    write_json(work/"manifest.json", dict(
        plan=plan, source=str(source), trace_files_sha256=trace_files,
        inputs_sha256={str(path):digest(path) for path in inputs}, steps=2,
        weights_sha256=result["weights_sha256"], tick_hz=hw.tick_hz,
        python=sys.version, numpy=np.__version__,
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        semantics="Whole native computation, optional physical result-row filter and compact GPU reduction."
    ))
    geometry, ops, expected = make_fixture(work, source, plan, result, hw, 2)
    operation_records = {(row["step"], row["operation"]): row for row in ops}
    output_plans = {}
    for step in range(2):
        for op, kind in (("as", "k"), ("av", "v")):
            selection = AttentionOutput.from_layout(geometry[kind], plan["input_length"] + step)
            selection.rows.astype("<u4", copy=False).tofile(work/"fixture"/f"{step}-{op}-output-rows")
            output_plans[step, op] = selection
    write_json(work/"fixture-hashes.json", {p.name:digest(p) for p in sorted((work/"fixture").iterdir())})
    binary = compile_probe(work)
    variants = CASES
    if args.with_direct:
        variants += (("direct-active", "direct", True),)
    if args.with_forwarding:
        variants += (("forward-active", "stream-compact", True),)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_case, work, binary, case, ops) for case in variants]
        cases = dict(f.result() for f in futures)
    rows = validate(work, hw, output_plans, operation_records, expected, cases, gpu_attention_times(source))
    with (work/"phases.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(work/"validation.json", dict(bitwise_native_selected=True,
        finite_fused_reference_matches=len(rows), raw_grf_and_fences_match=True,
        unchanged_physical_kv_update_counts=True, cases=list(cases),
        resource_scope="GPU fabric under shared architectural resource model; legacy dense reducer trace is also reported. Native PIM and return link measured."))
    print(work/"phases.csv", flush=True)


if __name__ == "__main__":
    main()
