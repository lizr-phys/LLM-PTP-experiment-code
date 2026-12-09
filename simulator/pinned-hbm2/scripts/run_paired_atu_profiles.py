#!/usr/bin/env python3
"""Matched ingress and KV profiles on the saved pretrained GPT-2 decode operands."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

from run_atu_stream_probe import (ROOT, LIBRARY, PROBE, PIM, collect, digest,
                                  read_json, round_up, write_json)

import numpy as np

from paise.ablation_reviewer import packed_attention
from paise.atu_pipeline import AtuRequestPipeline
from paise.atu_streaming import streamed_input
from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout, Layout


MODES = ("stock-dla", "dla", "direct", "stream-compact")
TRAIN_CAPTURE = "attention-inputs.npz"


def write_array(path, data, dtype):
    np.asarray(data, dtype=dtype).tofile(path)


def source_manifest(source, plan, hw_path):
    argument = read_json(source / "config.json")["arguments"]
    result = read_json(source / "result.json")
    capture = read_json(source / "attention-capture.json")
    for key in ("model", "input_length", "seed", "weights_dir"):
        if argument[key] != plan[key]:
            raise ValueError(f"GPU trace has the wrong {key}")
    if (argument["batch_size"] != plan["batch"] or argument["mode"] != "gpu_only"
            or argument["pim_kv_capacity"] != plan["kv_capacity"]
            or (ROOT / argument["hardware"]).resolve() != hw_path
            or capture["inputs_sha256"] != digest(source / TRAIN_CAPTURE)
            or result["data_kind"] != "pretrained_gpt2_fp16"
            or result["model"]["layers"] != 12):
        raise ValueError("Unexpected decode trace, checkpoint, or hardware")
    files = ("config.json", "result.json", "numerical.npz", "operators.csv",
             "tokens.csv", TRAIN_CAPTURE, "attention-capture.json", "execution.json")
    return result, {name: digest(source / name) for name in files}


def layouts_for(result, plan, hw):
    n = plan["batch"] * result["model"]["heads"]
    d = result["model"]["hidden"] // result["model"]["heads"]
    c, s = hw.pim["channels"], plan["kv_capacity"]
    return {"k": Layout(n, s, d, c, 4), "v": ColumnSequentialLayout(n, d, s, c, 1)}


def kv_record(hw, pipeline, layout, kind, position, values, base):
    (data, trace) = hw.dla_model.prepare_update(layout, position, kind, values)
    words, masks, payload = data
    expected = (layout.k_update if kind == "k" else layout.v_update)(position, values)
    if any(not np.array_equal(a, b) for a, b in zip(data, expected, strict=True)):
        raise ValueError("DLA and ATU masked work disagrees")
    for name, data, dtype in (("words", words, "<u8"), ("masks", masks, "<u2"),
                              ("payload", payload, "<u2")):
        if name == "payload" and np.asarray(data).dtype == np.float16:
            data = np.asarray(data).view(np.uint16)
        write_array(str(base) + "-" + name, data, dtype)
    masked = sum(int(mask).bit_count() for mask in masks)
    partial = sum(int(mask) != 65535 for mask in masks)
    if masked != values.size or len(words) != len(set(words)):
        raise ValueError("KV lane coverage changed")
    cost = pipeline.update_cost(words, values)
    p = pipeline.params
    cycle = pipeline.cycle_ticks
    grains = len({int(w) // (p["grain_bytes"] // 32) for w in words})
    local_bytes = 10 * len(words) + 2 * masked
    ready = max(round_up(grains, p["lookup_ports"]),
                round_up(masked, p["fp16_lanes_per_cycle"]),
                round_up(local_bytes, p["local_bytes_per_cycle"]))
    fill = round_up(len(words), p["word_queue_depth"]) * (p["lookup_latency_cycles"] + 2)
    merge = hw.trace_cost(hw.dla_model.merge(masks)).upper_ticks
    prep = hw.trace_cost(trace).upper_ticks
    compact = ready + fill + round_up(cost.memory_ticks + cost.descriptor_ticks, cycle)
    timing = (round_up(prep, cycle), round_up(cost.upper_ticks, cycle), compact,
              round_up(merge, cycle), 0, 0, 0, 0, 0, 0)
    return timing, dict(words=len(words), partial_words=partial, logical_lanes=masked,
                        compact_descriptor_bytes=local_bytes, dense_descriptor_bytes=len(words)*42)


def query_record(hw, pipeline, layout, op, context, query, base):
    active = query.shape[-1]
    packed = streamed_input(layout, query, active)
    ref = layout.inputs(np.pad(query, ((0, 0), (0, layout.cols-active))))
    if packed.tobytes() != ref.tobytes():
        raise ValueError("The ATU changed the real query payload")
    lanes = streamed_input(layout, np.ones_like(query), active)
    lanes = np.count_nonzero(lanes.reshape(packed.shape[0], -1, 16), axis=-1).astype(np.uint8)
    groups = np.arange(packed.shape[0], dtype=np.uint32) // layout.channels_per_group
    templates = groups[:, None] * lanes.shape[1] + np.arange(lanes.shape[1], dtype=np.uint32)
    _, first = np.unique(templates, return_index=True)
    if lanes.ravel()[first].sum() != query.size:
        raise ValueError("One logical query lane is missing from the stream")
    write_array(str(base) + "-input", packed, "<f2")
    write_array(str(base) + "-templates", templates, "<u4")
    write_array(str(base) + "-lanes", lanes, "u1")
    _, input_trace = hw.dla_model.inputs(layout, None, active, execute=False)
    # The existing output layout reduction is kept in all PIM routes.
    rows = context if op == "as" else None
    _, reduce_trace = hw.dla_model.reduce(layout, None, rows, execute=False)
    cost = pipeline.input_cost(layout, active)
    p = pipeline.params
    cycle = pipeline.cycle_ticks
    timing = (round_up(hw.trace_cost(input_trace).upper_ticks, cycle),
              round_up(cost.upper_ticks, cycle), 0, 0,
              round_up(cost.memory_ticks + cost.descriptor_ticks, cycle),
              p["word_queue_depth"], p["lookup_latency_cycles"] + 2,
              p["fp16_lanes_per_cycle"], p["local_bytes_per_cycle"],
              round_up(1, p["lookup_ports"]))
    return timing, dict(words=packed.size//16, logical_lanes=query.size,
                        reduction_ticks=hw.trace_cost(reduce_trace).upper_ticks), packed


def make_fixture(work, source, plan, result, hw, steps):
    geometry = layouts_for(result, plan, hw)
    pipeline = AtuRequestPipeline(hw, plan["atu_parameters"])
    if pipeline.cycle_ticks != hw.pim["cycle_ticks"] or hw.pim["channels"] != 64:
        raise ValueError("The native probe requires the original clock and geometry")
    if geometry["v"].matrices * geometry["v"].rows != 96 * 64:
        raise ValueError("This probe is limited to the native B8 compact update geometry")
    fixtures = work / "fixture"
    fixtures.mkdir()
    prefix = plan["input_length"] - 1
    arrays = {}
    with np.load(source / "numerical.npz", allow_pickle=False) as full:
        for kind, layout in geometry.items():
            arrays[kind] = full[kind][0].reshape(layout.matrices, -1,
                                                result["model"]["hidden"]//result["model"]["heads"])
            if arrays[kind].dtype != np.float16 or arrays[kind].shape[1] < prefix+steps:
                raise ValueError("KV trace has insufficient real FP16 positions")
            logical = np.zeros((layout.matrices, layout.rows, layout.cols), np.float16)
            if kind == "k":
                logical[:, :prefix] = arrays[kind][:, :prefix]
            else:
                logical[:, :, :prefix] = arrays[kind][:, :prefix].transpose(0, 2, 1)
            layout.pack(logical)
            write_array(fixtures / f"{kind}-initial", layout.image, "<f2")
    link = hw.gpu["gpu_pim_bandwidth_GBs"] * pipeline.cycle_ticks * 1e9 / hw.tick_hz
    dims = [d for layout in geometry.values() for d in (layout.physical_rows, layout.physical_cols)]
    schedule = [" ".join(map(str, (*dims, steps, link)))]
    records = []
    expected = {}
    with np.load(source / TRAIN_CAPTURE, allow_pickle=False) as ops:
        for step in range(steps):
            position = prefix + step
            context = position + 1
            for kind, layout in geometry.items():
                timing, data = kv_record(hw, pipeline, layout, kind, position,
                                         arrays[kind][:, position], fixtures / f"{step}-{kind}")
                records.append(dict(step=step, operation=kind, **data))
                schedule.append(" ".join(map(str, timing)))
            for op, kind, operand in (("as", "k", "q"), ("av", "v", "p")):
                layout = geometry[kind]
                query = ops[f"{operand}_s{context}_l0"].reshape(layout.matrices, -1)
                timing, data, packed = query_record(
                    hw, pipeline, layout, op, context, query, fixtures / f"{step}-{op}")
                records.append(dict(step=step, operation=op, **data))
                schedule.append(" ".join(map(str, timing)))
                if step in {0, steps//2, steps-1}:
                    active = context if op == "as" else None
                    expected[step, op] = packed_attention(layout, packed, active).tobytes()
            print(f"Prepared real operands at context {context}", flush=True)
    (fixtures / "schedule.txt").write_text("\n".join(schedule) + "\n", encoding="ascii")
    return geometry, records, expected


def native_runs(work, geometry, records, expected, modes, link, previous):
    binary = work / "atu-stream-probe"
    build = ["/usr/bin/g++", "-std=c++14", "-O2", "-I", str(ROOT/"src/pim"), "-I",
             str(PIM/"src"), "-I", str(PIM/"lib"), str(PROBE), str(LIBRARY), "-lpthread",
             "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi", "-o", str(binary)]
    write_json(work / "build.json", dict(argv=build, cwd=str(ROOT)))
    with (work / "compile.log").open("x") as log:
        subprocess.run(build, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                       timeout=90, check=True)
    native = {}
    hashes = {}
    load = {}
    for mode in modes:
        option = "dla" if mode == "link-dla" else mode
        paced = link and mode not in MODES[:2]
        if previous and mode in MODES[:2]:
            case = previous / mode
            if read_json(case / "execution.json")["exit_code"]:
                raise ValueError(f"Previous native {mode} did not complete")
            print(f"Validate earlier native {mode}", flush=True)
        else:
            print(f"Native {mode}", flush=True)
            case = work / mode
            case.mkdir()
            command = [str(binary), str(ROOT), str(work/"fixture"), str(case), option]
            if paced:
                command.append("linked")
            with (case / "stdout.log").open("x") as stdout:
                proc = subprocess.run(command, cwd=case, stdout=stdout,
                                      stderr=subprocess.STDOUT, timeout=720)
            write_json(case / "execution.json", dict(argv=command, exit_code=proc.returncode))
            proc.check_returncode()
        log = case / "stdout.log"
        rows, _ = collect(log, records)
        for line in log.read_text().splitlines():
            if line.startswith("HOST_LINK "):
                _, step, op, cycles = line.split()
                rows[int(step),op]["host_link_return_cycles"] = int(cycles)
        if paced and sum(r.get("host_link_return_cycles",0)>0 for r in rows.values()) != 2*len(records)//4:
            raise ValueError("Missing GPU-side return traffic")
        load[mode] = {fields[1]: int(fields[2]) for fields in
                      (line.split() for line in log.read_text().splitlines())
                      if fields and fields[0] == "INIT"}
        for item in records:
            key = (item["step"], item["operation"])
            value = rows[key]
            if key[1] in ("as", "av"):
                path = case / f"{key[0]}-{key[1]}.bin"
                sha = digest(path)
                if key in hashes and hashes[key] != sha:
                    raise ValueError(f"Native output differs for {mode}/{key}")
                if mode == MODES[0] and key in expected:
                    out = np.fromfile(path, dtype="<u2")
                    layout = geometry["k" if key[1] == "as" else "v"]
                    active = len(expected[key]) // (2*layout.matrices) if key[1] == "as" else None
                    ref = layout.reduce(out, active)
                    if ref.tobytes() != expected[key] or not np.isfinite(ref).all():
                        raise ValueError(f"Native numerical reference mismatch at {key}")
                hashes[key] = sha
                if mode != MODES[0]:
                    if value["grf_writes"] != item["words"] or value["logical_lanes"] != item["logical_lanes"]:
                        raise ValueError("Native query traffic has changed")
                if mode not in MODES[:2]:
                    for field in ("grf_writes", "grf_signature", "barriers"):
                        if value[field] != native["dla"][key][field]:
                            raise ValueError("Replayed command stream changed")
            elif value["physical_words"] != item["words"]:
                raise ValueError("Native KV traffic differs")
        native[mode] = rows
    if any(row != load["stock-dla"] for row in load.values()):
        raise ValueError("Different PIM initialization")
    return native, load["stock-dla"], hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "plan", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--link", action="store_true")
    parser.add_argument("--previous-unpaced", type=Path)
    args = parser.parse_args()
    source, plan_path, work = (p.resolve() for p in (args.source, args.plan, args.output))
    if not work.is_relative_to(ROOT/"results") or work == ROOT/"results":
        parser.error("Output must be a new directory under results")
    work.mkdir()
    plan = read_json(plan_path)
    hw_path = (ROOT / plan["hardware"]).resolve()
    hw = Hardware(hw_path)
    result, trace_files = source_manifest(source, plan, hw_path)
    steps = result["output_length"]
    if steps < 17 or result["input_length"] != plan["input_length"]:
        raise ValueError("Windowed-feedback diagnostic requires at least 17 common steps")
    previous = args.previous_unpaced.resolve() if args.previous_unpaced else None
    if previous and not args.link:
        parser.error("The earlier stock cases can be reused for the link comparison")
    if previous and read_json(previous/"manifest.json")["trace_files_sha256"] != trace_files:
        raise ValueError("Previous unpaced comparison has different real inputs")
    modes = (*MODES[:2], "link-dla", *MODES[2:]) if args.link else MODES
    files = [Path(__file__), Path(__file__).with_name("run_atu_stream_probe.py"), plan_path,
             hw_path, PROBE, LIBRARY, ROOT/hw.pim["device_ini"], ROOT/hw.pim["system_ini"]]
    files.extend(ROOT/"src/paise"/name for name in
                 ("model.py", "layout.py", "atu_streaming.py", "atu_pipeline.py",
                  "ablation_reviewer.py", "hardware.py", "dla_trace.py", "experiment.py"))
    if previous:
        files.extend(previous/name for name in ("manifest.json", "fixture-hashes.json"))
        files.extend(previous/mode/name for mode in MODES[:2]
                     for name in ("execution.json", "stdout.log"))
    write_json(work / "manifest.json", dict(
        explicit_link=args.link, previous_unpaced=str(previous) if previous else None,
        source=str(source), steps=steps, trace_files_sha256=trace_files,
        plan=plan, inputs_sha256={str(p): digest(p) for p in files},
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        numpy=np.__version__, python=sys.version,
        weights_sha256=result["weights_sha256"], tick_hz=hw.tick_hz,
        pim_cycle_ticks=hw.pim["cycle_ticks"],
        source_layer=0, operands="real captured GPU AS query, AV probability, and KV prefix/updates"))
    geometry, records, expected = make_fixture(work, source, plan, result, hw, steps)
    hashes = {p.name: digest(p) for p in sorted((work/"fixture").iterdir())}
    write_json(work/"fixture-hashes.json", hashes)
    if previous and read_json(previous/"fixture-hashes.json") != hashes:
        raise ValueError("Previous stock comparison used a different fixture")
    native, load, output_hashes = native_runs(work, geometry, records, expected, modes, args.link, previous)
    items = {"step","operation","words","logical_lanes","partial_words",
             "compact_descriptor_bytes","dense_descriptor_bytes","reduction_ticks"}
    rows = [dict(mode=mode, **item, **{k:v for k,v in native[mode][item["step"], item["operation"]].items()
                                      if k not in items})
            for mode in modes for item in records]
    with (work/"native.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    write_json(work/"validation.json", dict(
        native_modes=list(modes), load_cycles=load, matched_outputs=len(output_hashes),
        explicit_link=args.link, reused_unpaced=bool(previous),
        independent_reference_checks=len(expected),
        result_hashes={f"{step}-{op}": sha for (step, op), sha in output_hashes.items()},
        query_upload_signatures_match=True, source_layout_and_masks_match=True))
    print(work/"native.csv", flush=True)


if __name__ == "__main__":
    main()
