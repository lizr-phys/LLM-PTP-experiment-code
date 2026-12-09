#!/usr/bin/env python3
"""Run matched GPU-only or native-PIM decode on a verified GPT-2 prefill checkpoint."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paise.active_study import ATTENTION, FC, ActiveStudyExecutor
from paise.active_output import AttentionOutput
from paise.c_key_migration import ResidentKeyStudyExecutor
from paise.hardware import Hardware
from paise.model import KVCache, SPECS, Transformer, check_decode_workload
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_profile(probe, source, frontend, output_path, cycle_ticks):
    manifest = read_json(probe / "manifest.json")
    if (Path(manifest["source"]).resolve() != source
            or manifest["trace_files_sha256"]["operators.csv"] != sha(source / "operators.csv")):
        raise ValueError("Native calibration and checkpoint do not match")
    if not read_json(probe / "validation.json")["bitwise_native_selected"]:
        raise ValueError("Native calibration is not validated")
    name = "forward" if frontend == "atu_forward" else frontend
    case = f"{name}-{'active' if output_path == 'active' else 'full'}"
    with (probe / "phases.csv").open(newline="") as file:
        sample = [row for row in csv.DictReader(file) if row["case"] == case]
    text = (probe / case / "stdout.log").read_text()
    load = {fields[1]: int(fields[2]) for fields in (line.split() for line in text.splitlines())
            if fields and fields[0] == "INIT"}
    result = {}
    for name, short, kind in zip(ATTENTION, ("as","av"), ("k","v"), strict=True):
        rows = [row for row in sample if row["operator"] == short]
        if len(rows) != 2 or len(load) != 2:
            raise ValueError("Native calibration set is incomplete")
        result[name] = {
            "gpu_ticks": round(median(int(row["gpu_ticks"]) for row in rows)),
            "pim_ticks": round(median(sum(int(row[key]) for key in (
                "kernel_ticks", "controller_readback_ticks", "link_return_ticks")) for row in rows)),
            "load_ticks": load[kind] * cycle_ticks,
            "runtime_ticks": round(median(sum(int(row[key]) for key in (
                "prepare_ticks", "reduce_ticks", "kv_ticks")) for row in rows)),
        }
    return result


def read_fc_profile(directory, workload, spec, hw, frontend, weights_sha256):
    manifest=read_json(directory/"manifest.json")
    measured=read_json(directory/"result.json")
    if read_json(directory/"execution.json")["exit_code"] or not measured["source_capture_bitwise"]:
        raise ValueError("FC qualification did not complete its native numeric checks")
    batch=manifest.get("effective_batch",manifest["plan"]["batch"])
    if batch!=workload["batch"] or manifest["weights_sha256"]!=weights_sha256:
        raise ValueError("FC qualification batch or weights differ from decode")
    source=read_json(Path(manifest["source"])/"result.json")
    if source["hardware"]!=hw.data or manifest["plan"]["model"]!=spec.name:
        raise ValueError("FC qualification hardware or model differ")
    shapes={"qkv":(3*spec.hidden,spec.hidden),"projection":(spec.hidden,spec.hidden),
            "ffn_up":(spec.intermediate,spec.hidden),"ffn_down":(spec.hidden,spec.intermediate)}
    from paise.layout import Layout
    profiles={}
    sample="direct" if frontend=="dla" else "atu_forward"
    for name,(rows,columns) in shapes.items():
        candidates=[r for r in measured["rows"] if r["operator"]==name and r["frontend"]==sample]
        if len(candidates)!=1 or not candidates[0]["bitwise"]:
            raise ValueError("Incomplete native FC sample at "+name)
        observed=candidates[0]
        layout=Layout(batch,rows,columns,hw.pim["channels"],1)
        output=AttentionOutput.from_layout(layout,rows)
        if (observed["physical_bytes"]!=layout.physical_bytes
                or observed["output_bytes"]!=output.bytes
                or observed["upload_bytes"]!=layout.physical_rows//64*layout.physical_cols*2):
            raise ValueError("FC native geometry disagrees at "+name)
        prepare=0
        if frontend=="dla":
            prepare=hw.trace_cost(hw.dla_model.inputs(layout,None,columns,execute=False)[1]).upper_ticks
        bias=np.zeros(rows,dtype=np.float16)
        profiles[name]=dict(gpu_ticks=observed["gpu_ticks"],
            pim_ticks=observed["native_query_ticks"],load_ticks=observed["load_ticks"],
            runtime_ticks=prepare+output.cost(hw,bias).upper_ticks)
    return profiles


def load_prefix(path, cache, args):
    source = read_json(path / "result.json")
    if (source["mode"] != "gpu_only" or source["input_length"] != args["input_length"]
            or source["batch"] != args["batch"] or source["pim_kv_capacity"] != args["kv_capacity"]
            or source["seed"] != args["seed"] or source["output_length"] < args["output_length"]
            or source["model"]["name"] != args["model"]):
        raise ValueError("Prefill checkpoint parameters do not match")
    prefix = args["input_length"] - 1
    with np.load(path / "numerical.npz", allow_pickle=False) as arrays:
        for key in ("k", "v"):
            src = arrays[key][..., :prefix, :]
            target = getattr(cache, key)[..., :prefix, :]
            if src.shape != target.shape or src.dtype != np.float16:
                raise ValueError("Invalid canonical prefill tensor")
            target[...] = src
        prompt = arrays["prompt"]
    cache.length = prefix
    expected_prompt = np.random.default_rng(args["seed"]).integers(
        0, source["model"]["vocab"], (args["batch"], args["input_length"]), dtype=np.int64)
    if not np.array_equal(prompt, expected_prompt):
        raise ValueError("Checkpoint prompt is inconsistent")
    return prompt, source


def run(args, out):
    source = args.source.resolve()
    workload = read_json(args.plan)
    workload["output_length"] = args.steps
    if args.steps < 1 or workload["input_length"] + args.steps - 1 > workload["kv_capacity"]:
        raise ValueError("Decode length exceeds the declared KV capacity")
    spec = SPECS[workload["model"]]
    hw = Hardware((ROOT / workload["hardware"]).resolve())
    batch, prompt_size = workload["batch"], workload["input_length"]
    weights = GPT2Weights(ROOT / workload["weights_dir"])
    cache = KVCache(spec, batch, workload["kv_capacity"])
    prompt, reference = load_prefix(source, cache, workload)
    if reference["weights_sha256"] != weights.sha256 or reference["hardware"] != hw.data:
        raise ValueError("Checkpoint weights or hardware are different")
    bindings = args.library.resolve() if args.variant != "gpu_only" else None
    paths = [Path(__file__), args.plan.resolve(), ROOT/"src/paise/active_study.py",
             ROOT/"src/paise/active_output.py", ROOT/"src/paise/study_backend.py",
             ROOT/"src/paise/c_key_migration.py", ROOT/"src/paise/dla_trace.py",
             ROOT/"src/paise/ablation_reviewer.py", ROOT/"src/paise/model.py",
             ROOT/"src/paise/pretrained.py", ROOT/"src/paise/hardware.py",
             ROOT/"src/paise/feedback_rule_study.py", ROOT/"src/paise/r2c2_feedback.py",
             ROOT/"src/paise/statistics.py", ROOT/"src/paise/atu_pipeline.py", ROOT/"src/paise/atu_streaming.py",
             ROOT/"src/paise/scheduler.py", ROOT/"src/paise/layout.py",
             ROOT/"src/pim/attention_session.cpp", ROOT/"src/pim/study_memory.h",
             ROOT/"src/pim/tensor_backend.cpp", ROOT/"CMakeLists.txt", hw.path,
             ROOT/hw.pim["device_ini"], ROOT/hw.pim["system_ini"],
             *[source/file for file in ("config.json","operators.csv","result.json","numerical.npz")]]
    profile = None
    if args.variant == "auto":
        probe = args.probe.resolve()
        profile = read_profile(probe, source, args.frontend, args.output_path, hw.pim["cycle_ticks"])
        paths.extend(probe/name for name in ("manifest.json", "phases.csv", "validation.json"))
        if args.fc_profile is not None:
            profile.update(read_fc_profile(args.fc_profile,workload,spec,hw,args.frontend,weights.sha256))
            paths.extend(args.fc_profile/name for name in ("manifest.json","execution.json","result.json","fc-inputs.npz"))
    if bindings:
        paths.append(bindings)
    write_json(out / "manifest.json", dict(workload=workload, source=str(source), variant=args.variant,
        frontend=args.frontend, output_path=args.output_path, native_profile=profile,fc_profile=str(args.fc_profile) if args.fc_profile else None,
        feedback=dict(rule=args.feedback, window=args.feedback_window, smoothing=args.feedback_smoothing),
        key_layout=args.key_layout,copy_overlap=args.copy_overlap,key_copy_policy=args.key_copy_policy,
        weights_sha256=weights.sha256, files_sha256={str(path):sha(path) for path in paths},
        python=sys.version, numpy=np.__version__, cwd=os.getcwd(), argv=sys.argv,
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()))
    backend = StudyBackend(hw, ROOT, bindings)
    try:
        stats = Statistics(backend)
        executor_type = ActiveStudyExecutor
        extra = {}
        if args.key_layout != "absent":
            executor_type = ResidentKeyStudyExecutor
            extra = dict(key_layout=args.key_layout,decode_steps=args.steps,copy_overlap=args.copy_overlap,copy_policy=args.key_copy_policy)
        executor = executor_type(
            spec, hw, backend, stats, "gpu_only" if args.variant == "gpu_only" else "paise",
            batch, prompt_size, offload_policy=args.variant,
            pim_kv_capacity=workload["kv_capacity"], frontend=args.frontend,
            output_path=args.output_path, atu_parameters=workload["atu_parameters"],
            native_profile=profile, verify_pim=True, feedback_rule=args.feedback,
            feedback_window=args.feedback_window, feedback_smoothing=args.feedback_smoothing, **extra,
        )
        model = Transformer(spec, workload["seed"], executor, weights=weights)
        executor.set_phase("prefill")
        prefill_ticks = reference["timing"]["start_tick"]
        backend.elapse(prefill_ticks)
        stats.record("prefill.checkpoint", "gpu_compute", -1, 0, prefill_ticks)

        if args.variant == "gpu_only":
            placement = {"plan": {}}
        else:
            placement = executor.make_plan()
            executor.initialize(model, cache)
        write_json(out/"placement.json", placement)
        print("PREFILL", prefill_ticks, "INITIALIZE", backend.now()-prefill_ticks, flush=True)

        stats.start = backend.now()
        token = prompt[:, -1:]
        generated, logits, hidden = [], [], []
        for step in range(args.steps):
            executor.set_phase("decode", step)
            result = model.forward(token, cache)[:, -1, :]
            token = np.argmax(result, axis=-1).astype(np.int64)[:, None]
            if cache.length != prompt_size+step or not np.isfinite(result).all():
                raise ValueError("Invalid autoregressive KV growth or numerical output")
            if args.key_layout != "absent":
                executor.finish_decode_step(cache)
            generated.append(token[:, 0].copy())
            logits.append(result.copy())
            hidden.append(model.last_hidden[:, 0].copy())
            print("TOKEN", step, "ELAPSED", backend.now()-stats.start,
                  "PIM_CHECKS", executor.pim_reference_checks, flush=True)
        stats.end = backend.now()
        if args.key_layout != "absent":
            write_json(out/"key-remap-validation.json", executor.verify_key_layout(cache))
            if executor.bank_events:
                with (out/"key-bank-events.csv").open("x",newline="") as stream:
                    writer=csv.DictWriter(stream,list(executor.bank_events[0]))
                    writer.writeheader()
                    writer.writerows(executor.bank_events)
            if executor.background_events:
                with (out/"key-background-events.csv").open("x",newline="") as stream:
                    writer=csv.DictWriter(stream,sorted({k for r in executor.background_events for k in r}))
                    writer.writeheader()
                    writer.writerows(executor.background_events)
        workload_checks = check_decode_workload(executor.calls, spec, args.steps, prompt_size, batch)
        np.savez(out/"numerical.npz", prompt=prompt, tokens=np.stack(generated),
                 logits=np.stack(logits), hidden=np.stack(hidden),
                 k=cache.k[...,:cache.length,:], v=cache.v[...,:cache.length,:])
        timing = stats.finish(out)
        feedback = executor.feedback_rows
        if feedback:
            with (out/"feedback.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, list(feedback[0]))
                writer.writeheader()
                writer.writerows(feedback)
        write_json(out/"result.json", dict(
            timing=timing, prefill_ticks=prefill_ticks, init_ticks=stats.start-prefill_ticks,
            placement=placement, workload_checks=workload_checks,
            pim_reference_checks=executor.pim_reference_checks,
            fc_initial_weight_checks=executor.fc_initial_weight_checks,
            feedback=dict(rule=args.feedback, decisions=len(feedback),
                          pim_samples=sum(r["observed_pim_ticks"] is not None for r in feedback),
                          gpu_switch_calls=sum(r["resource"]=="gpu" for r in feedback),
                          updates=sum(state.updates for state in executor.feedback_states.values())),
            average_step_us=timing["simulated_seconds"] / args.steps * 1e6,
            amortized_token_us=timing["simulated_seconds"] / (batch*args.steps) * 1e6,
            throughput_tokens_s=batch*args.steps/timing["simulated_seconds"],
            scope="full functional autoregressive decode with linked native PIM and architectural GPU; prefill checkpoint verified",
        ))
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "plan", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--variant", choices=("gpu_only","as_only","as_av","auto"), required=True)
    parser.add_argument("--frontend", choices=("dla","atu","atu_forward"), default="dla")
    parser.add_argument("--output-path", choices=("dense","active"), default="active")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--fc-profile",type=Path,help="Include all FC candidates using a verified native qualification")
    parser.add_argument("--key-layout", choices=("absent","fixed","migrate"), default="absent")
    parser.add_argument("--copy-overlap", choices=("serialized","gpu-tail"), default="serialized")
    parser.add_argument("--key-copy-policy",choices=("per-step","fill-idle"),default="per-step")
    parser.add_argument("--feedback", choices=("static","prose_multiply","algorithm1_subtract"),
                        default="static")
    parser.add_argument("--feedback-window", type=int, default=16)
    parser.add_argument("--feedback-smoothing", type=float, default=.8)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if args.library is None:
        build = "active-attention-forward" if args.frontend == "atu_forward" else "active-attention"
        args.library = ROOT/"build"/build/"libpaise_study.so"
    if args.key_layout != "absent":
        if args.variant != "auto" or args.steps < 6:
            parser.error("Joint K layouts use natural auto placement and at least six decode steps")
        if str(args.library).endswith(("active-attention/libpaise_study.so",
                                              "active-attention-forward/libpaise_study.so")):
            args.library = ROOT/"build/active-remap/libpaise_study.so"
    if args.key_copy_policy == "fill-idle" and args.copy_overlap != "gpu-tail":
        parser.error("Idle-window filling requires the measured GPU-only resource window")
    if args.fc_profile is not None and args.frontend=="atu":
        parser.error("FC qualification corresponds to DLA or template-forwarding ATU")
    if args.fc_profile is not None and (args.variant!="auto" or args.output_path!="active"):
        parser.error("FC qualification applies to automatic placement with compact output")
    if args.variant == "auto" and args.probe is None:
        parser.error("--variant auto requires --probe")
    if args.feedback != "static" and args.variant != "auto":
        parser.error("Feedback comparisons require the common natural auto starting plan")
    if args.feedback_window < 1 or not 0 < args.feedback_smoothing < 1:
        parser.error("The feedback window and smoothing must be positive and stable")
    out = args.output.resolve()
    if not out.is_relative_to(ROOT/"results") or out == ROOT/"results":
        parser.error("Use a new output directory under results/")
    out.mkdir()
    for name in ("source", "plan", "probe", "library", "fc_profile"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    os.chdir(out)
    start = time.monotonic()
    code = 1
    try:
        run(args, out)
        code = 0
    finally:
        write_json(out/"execution.json", dict(exit_code=code, wall_seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
