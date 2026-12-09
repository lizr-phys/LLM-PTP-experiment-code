#!/usr/bin/env python3
"""Test just-in-time ATU delivery and compact KV on the pinned PIM simulator."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.atu_pipeline import AtuRequestPipeline
from paise.atu_streaming import streamed_input
from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout, Layout


SOURCE = ROOT / "results/ablation-aligned-20261117/layer-probe-02"
LIBRARY = ROOT / "build/backend/lib/libpimsim.a"
PROBE = ROOT / "tests/atu_stream_probe.cpp"
PIM = ROOT / "vendor/gem5-pim/ext/pimsim/PIMSimulator"
MODES = ("dla", "serial", "stream", "compact", "stream-compact")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as file:
        return {(int(row["token"]), row["name"]): int(row["duration_ticks"])
                for row in csv.DictReader(file) if row["phase"] == "decode"}


def round_up(value, unit):
    return (int(value) + int(unit) - 1) // int(unit)


def build_fixture(output, previous, plan, hardware):
    params = plan["atu_parameters"]
    pipeline = AtuRequestPipeline(hardware, params)
    sync_cycle = hardware.pim["cycle_ticks"]
    expected = (plan["model_layers"], plan["batch"], plan["input_length"],
                plan["output_length"], plan["kv_capacity"])
    if expected != (1, 8, 512, 2, 1024) or pipeline.cycle_ticks != sync_cycle:
        raise ValueError("This replay is qualified for the existing GPT-2 B8 layer probe")
    channels = hardware.pim["channels"]
    if channels != 64 or pipeline.word_bytes != 32:
        raise ValueError("Packed replay requires the existing 64-channel geometry")
    heads, dim = 12, 64
    matrices = plan["batch"] * heads
    capacity = plan["kv_capacity"]
    layouts = {
        "k": Layout(matrices, capacity, dim, channels, 4),
        "v": ColumnSequentialLayout(matrices, dim, capacity, channels, 1),
    }
    baseline = rows(previous / "fixed-dla/operators.csv")
    previous_atu = rows(previous / "fixed-atu/operators.csv")
    rng = np.random.default_rng(plan["seed"])
    with np.load(previous / "fixed-atu/numerical.npz", allow_pickle=False) as saved:
        cache = {kind: saved[kind].reshape(matrices, -1, dim) for kind in layouts}
    prefix = plan["input_length"] - 1
    key = np.zeros((matrices, capacity, dim), np.float16)
    value = np.zeros((matrices, dim, capacity), np.float16)
    key[:, :prefix, :] = cache["k"][:, :prefix, :]
    value[:, :, :prefix] = cache["v"][:, :prefix, :].transpose(0, 2, 1)
    for kind, logical in (("k", key), ("v", value)):
        layout = layouts[kind]
        layout.pack(logical)
        layout.image.astype("<f2", copy=False).tofile(output / f"{kind}-initial")

    dims = [str(size) for layout in layouts.values()
            for size in (layout.physical_rows, layout.physical_cols)]
    link = hardware.gpu["gpu_pim_bandwidth_GBs"] * sync_cycle * 1e9 / hardware.tick_hz
    schedule = [" ".join([*dims, str(plan["output_length"]), str(link)])]
    records = []
    for step in range(plan["output_length"]):
        position = prefix + step
        for kind, layout in layouts.items():
            logical = cache[kind][:, position, :]
            update = layout.k_update if kind == "k" else layout.v_update
            words, masks, payload = update(position, logical)
            base = output / f"{step}-{kind}"
            for label, data, dtype in (("words", words, "<u8"), ("masks", masks, "<u2"),
                                       ("payload", payload, "<u2")):
                array = np.asarray(data)
                if label == "payload" and array.dtype == np.float16:
                    array = array.view(np.uint16)
                array.astype(dtype, copy=False).tofile(str(base) + "-" + label)
            cost = pipeline.update_cost(words, logical)
            if cost.upper_ticks != previous_atu[(step, f"kv.{kind}.index")]:
                raise ValueError("Native fixture update preparation failed to reconstruct")
            masked_lanes = sum(int(mask).bit_count() for mask in masks)
            if masked_lanes != logical.size:
                raise ValueError("Compact layout did not cover all modified FP16 lanes")
            compact_bytes = masked_lanes * 2 + len(words) * 10
            grains = len({int(word) // (params["grain_bytes"] // 32) for word in words})
            lookup = round_up(grains, params["lookup_ports"])
            route = round_up(masked_lanes, params["fp16_lanes_per_cycle"])
            issue = round_up(compact_bytes, params["local_bytes_per_cycle"])
            fill = round_up(len(words), params["word_queue_depth"]) * (
                params["lookup_latency_cycles"] + 2)
            source_setup = round_up(cost.memory_ticks + cost.descriptor_ticks, sync_cycle)
            serial = round_up(cost.upper_ticks, sync_cycle)
            compact = max(lookup, route, issue) + fill + source_setup
            merge = round_up(previous_atu.get((step, f"kv.{kind}.merge"), 0), sync_cycle)
            numbers = (round_up(baseline[(step, f"kv.{kind}.index")], sync_cycle),
                       serial, compact, merge, 0, 0, 0, 0, 0, 0)
            schedule.append(" ".join(map(str, numbers)))
            records.append(dict(step=step, operation=kind, words=len(words),
                                selected_lanes=masked_lanes,
                                serial_bytes=len(words)*42, compact_bytes=compact_bytes,
                                partial_words=sum(int(m) != 65535 for m in masks)))

        for op, layout, active in (("as", layouts["k"], dim),
                                   ("av", layouts["v"], position + 1)):
            query = (rng.integers(-3, 4, size=(matrices, active)) /
                     512).astype(np.float16)
            packed = streamed_input(layout, query, active)
            lanes = streamed_input(layout, np.ones_like(query), active)
            lanes = np.count_nonzero(lanes.reshape(packed.shape[0], -1, 16),
                                     axis=-1).astype(np.uint8)
            packed_rows, word_columns = lanes.shape
            groups = np.arange(packed_rows, dtype=np.uint32) // layout.channels_per_group
            templates = groups[:, None] * word_columns + np.arange(word_columns, dtype=np.uint32)
            _, first = np.unique(templates, return_index=True)
            if int(lanes.ravel()[first].sum()) != query.size:
                raise ValueError("Template accounting failed to reconstruct logical lane work")
            base = output / f"{step}-{op}"
            packed.astype("<f2", copy=False).tofile(str(base) + "-input")
            templates.astype("<u4", copy=False).tofile(str(base) + "-templates")
            lanes.tofile(str(base) + "-lanes")
            cost = pipeline.input_cost(layout, active)
            if cost.upper_ticks != previous_atu[(step, op + ".input")]:
                raise ValueError("Native fixture query preparation failed to reconstruct")
            numbers = (round_up(baseline[(step, op + ".input")], sync_cycle),
                       round_up(cost.upper_ticks, sync_cycle), 0, 0,
                       round_up(cost.memory_ticks + cost.descriptor_ticks, sync_cycle),
                       params["word_queue_depth"], params["lookup_latency_cycles"] + 2,
                       params["fp16_lanes_per_cycle"], params["local_bytes_per_cycle"],
                       round_up(1, params["lookup_ports"]))
            schedule.append(" ".join(map(str, numbers)))
            records.append(dict(step=step, operation=op, words=packed.size//16,
                                logical_lanes=query.size, template_words=len(first)))
    (output / "schedule.txt").write_text("\n".join(schedule) + "\n", encoding="ascii")
    return records


def collect(log, operations):
    records = {}
    total = None
    for line in log.read_text(errors="replace").splitlines():
        row = line.split()
        if not row:
            continue
        if row[0] == "TOTAL":
            total = int(row[1])
        if row[0] in ("QUERY", "KV"):
            key = (int(row[1]), row[2])
            fields = ("cycles", "prep_cycles", "kernel_cycles", "readback_cycles",
                      "grf_writes", "producer_ready_cycles",
                      "grf_signature", "logical_lanes", "barriers") if row[0] == "QUERY" else (
                          "cycles", "prep_cycles", "read_cycles", "merge_cycles",
                          "write_cycles", "physical_words")
            records[key] = dict(zip(fields, map(int, row[3:]), strict=True))
    expected = {(op["step"], op["operation"]) for op in operations}
    if records.keys() != expected or total != sum(item["cycles"] for item in records.values()):
        raise ValueError("Native probe phases do not close")
    return records, total


def run_probe(work):
    plan = read_json(SOURCE / "ingress-plan.json")
    hardware_file = ROOT / plan["hardware"]
    hardware = Hardware(hardware_file)
    previous = SOURCE / "ingress"
    fixture = work / "fixture"
    fixture.mkdir()
    operations = build_fixture(fixture, previous, plan, hardware)
    binary = work / "atu-stream-probe"
    compile_cmd = [
        "/usr/bin/g++", "-std=c++14", "-O2", "-I", str(ROOT / "src/pim"),
        "-I", str(PIM / "src"), "-I", str(PIM / "lib"),
        str(PROBE), str(LIBRARY), "-lpthread",
        "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi", "-o", str(binary),
    ]
    inputs = [SOURCE / "ingress-plan.json", hardware_file, Path(__file__), PROBE, LIBRARY,
              ROOT / "src/paise/atu_pipeline.py", ROOT / "src/paise/atu_streaming.py",
              ROOT / "src/paise/layout.py", ROOT / "src/pim/tensor_backend.cpp",
              PIM / "src/tests/PIMKernel.cpp", ROOT / hardware.pim["device_ini"],
              ROOT / hardware.pim["system_ini"]]
    inputs.extend(previous / case / "operators.csv" for case in ("fixed-dla", "fixed-atu"))
    inputs.append(previous / "fixed-atu/numerical.npz")
    write_json(work / "manifest.json", dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        compiler=subprocess.check_output(["/usr/bin/g++", "--version"], text=True).splitlines()[0],
        interpreter=sys.version, numpy=np.__version__, workload=plan, compile_argv=compile_cmd,
        inputs_sha256={str(p): digest(p) for p in inputs},
        generated_fixture_sha256={p.name: digest(p) for p in sorted(fixture.iterdir())},
        operations=operations, arms=list(MODES)))
    with (work / "compile.log").open("x") as file:
        subprocess.run(compile_cmd, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT,
                       timeout=60, check=True)
    print("Built probe", flush=True)

    ns_per_cycle = hardware.pim_cycle_ns
    results = {}
    for mode in MODES:
        case = work / mode
        case.mkdir()
        command = [str(binary), str(ROOT), str(fixture), str(case), mode]
        log = case / "stdout.log"
        print("Start", mode, flush=True)
        with log.open("x") as file:
            status = subprocess.run(command, cwd=case, timeout=600, stdout=file,
                                    stderr=subprocess.STDOUT)
        write_json(case / "execution.json", dict(argv=command, exit_code=status.returncode))
        if status.returncode:
            raise RuntimeError(f"Probe {mode} failed, see {log}")
        results[mode] = collect(log, operations)
        print("Finish", mode, flush=True)

    answer = {}
    pairs = [(op["step"], op["operation"]) for op in operations if "template_words" in op]
    baseline, _ = results["dla"]
    for mode, (records, total) in results.items():
        keys = ("grf_writes", "grf_signature", "logical_lanes", "barriers")
        for identity in pairs:
            if any(records[identity][key] != baseline[identity][key] for key in keys):
                raise ValueError("PIM input transaction signature changed")
            filename = f"{identity[0]}-{identity[1]}.bin"
            left = (work / "dla" / filename).read_bytes()
            right = (work / mode / filename).read_bytes()
            if left != right or not any(left):
                raise ValueError("PIM output differs or is all-zero")
        for identity in records.keys() - set(pairs):
            if records[identity]["physical_words"] != baseline[identity]["physical_words"]:
                raise ValueError("The physical KV update length changed")
        group = Counter()
        for (_, op), row in records.items():
            group[op] += row["cycles"]
        answer[mode] = dict(total_cycles=total, total_us=total*ns_per_cycle/1000,
                            by_operation_us={k: v*ns_per_cycle/1000 for k, v in group.items()},
                            operations=[dict(step=key[0], operation=key[1], **row)
                                        for key, row in records.items()])
    write_json(work / "summary.json", dict(
        status="matched_transaction_probe", cycle_ns=ns_per_cycle,
        native_query_outputs_bitwise_equal=True, grf_transaction_signatures_equal=True,
        masked_updates_keep_physical_words=True,
        scope="Same physical layout, recorded K/V, nonzero synthetic query. Time covers input "
              "preparation, PIM kernel and readback, and masked K/V update including merge. "
              "GPU Transformer computation is outside the probe.",
        results=answer))
    print(work / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory == ROOT / "results" or not directory.is_relative_to(ROOT / "results"):
        parser.error("Use a new directory under results")
    directory.mkdir(exist_ok=False)
    run_probe(directory)
