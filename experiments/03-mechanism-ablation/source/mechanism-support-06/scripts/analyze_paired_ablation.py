#!/usr/bin/env python3
"""Evaluate matched A/B/C comparisons without fitting device or paper latencies."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from run_paired_atu_profiles import ROOT, digest, layouts_for, read_json, write_json
from paise.ablation_reviewer import MappedValues
from paise.feedback_rule_study import feedback_score
from paise.hardware import Hardware
from paise.paper import PaperCoefficients, algorithm1
from paise.ptp_fixture import FixtureCostModel


PAISE = ROOT / "results/ablation-aligned-20261117/system-controls"
C_CONFIG = ROOT / "configs/experiments/c-remap-fixture-chunked-20261105.json"
NAMES = {"as": "attention_scores", "av": "attention_values"}


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def sole_case(path, pattern):
    cases = list(path.glob(pattern))
    if len(cases) != 1:
        raise ValueError(f"Expected a single base run under {path}")
    return cases[0]


def baseline_receipts(source, plan, cells):
    # Both previous actual baseline processes must reproduce the new trace's
    # first 16 decode steps exactly. The new run only extends the horizon.
    timing = [int(row["duration_ticks"]) for row in records(source/"tokens.csv")]
    checks = {}
    for role in ("gpu_only", "paise"):
        path = sole_case(PAISE, f"*-{role}-*")
        src = read_json(path/"config.json")["arguments"]
        checks[role] = dict(path=str(path), files_sha256={name:digest(path/name) for name in
                            ("config.json", "result.json", "tokens.csv", "numerical.npz",
                             "execution.json")})
        for key in ("hardware", "model", "input_length", "weights_dir", "seed"):
            if src[key] != plan[key]:
                raise ValueError(f"Baseline {role} differs in {key}")
        if src["pim_kv_capacity"] != plan["kv_capacity"] or src["batch_size"] != plan["batch"]:
            raise ValueError("Baseline batch or KV capacity differs")
        ref = read_json(path/"result.json")
        if ref["weights_sha256"] != cells["weights_sha256"] or ref["precision"] != cells["precision"]:
            raise ValueError("Baseline has a different checkpoint or arithmetic")
        count = src["output_length"]
        if count != 16 or timing[:count] != [int(r["duration_ticks"]) for r in records(path/"tokens.csv")]:
            raise ValueError("Native baseline does not reproduce the first 16 timing steps")
        with np.load(path/"numerical.npz", allow_pickle=False) as old, \
                np.load(source/"numerical.npz", allow_pickle=False) as new:
            for key in old.files:
                if key == "prompt":
                    other = new[key]
                elif key in ("k", "v"):
                    other = new[key][..., :old[key].shape[-2], :]
                else:
                    other = new[key][:count]
                if old[key].shape != other.shape or old[key].tobytes() != other.tobytes():
                    raise ValueError(f"Baseline {role} has different {key}")
        checks[role]["verified_prefix_steps"] = count
    return read_json(Path(checks["paise"]["path"])/"result.json"), checks


def natural_audit(native, source, paise, result, plan, hw, cases):
    layers = result["model"]["layers"]
    trace_ops = defaultdict(dict)
    for row in records(source/"operators.csv"):
        if row["phase"] != "decode" or row["name"] not in NAMES.values():
            continue
        step, layer = int(row["token"]), int(row["layer"])
        trace_ops[step, layer][row["name"]] = int(row["duration_ticks"])
    spec = result["model"]
    geometry = layouts_for(result, plan, hw)
    coefficients = {item["operator"]:item for item in paise["plan"]["coefficients"]}
    if any(value != "gpu" for row in paise["plan"]["plan"].values() for value in row.values()):
        raise ValueError("This trace audit uses the independently executed all-GPU PAISE plan")
    cycle = hw.pim["cycle_ticks"]
    rows = []
    for (step, layer), gpu in trace_ops.items():
        context = plan["input_length"]+step
        for op, value in NAMES.items():
            kind = "k" if op == "as" else "v"
            layout = geometry[kind]
            row = coefficients[value]
            local = PaperCoefficients(row["alpha"], row["beta"], row["gamma"],
                                      "independent locally profiled PAISE control")
            u = algorithm1(value, layout.matrices*layout.rows, layout.cols,
                           layout.physical_rows, layout.physical_cols, layers, spec["heads"],
                           context, spec["max_sequence"], local)["incentive"]
            t_static = row["pim_ticks"] + row["runtime_dla_ticks"]
            path = native["stream-compact", step, op]
            kv = native["stream-compact", step, kind]
            a_steady = path["cycles"]*cycle + path["reduction_ticks"]
            # Offline screening uses measured service for the same shapes.
            # It is never fed back to the actual policy as an observation.
            a_with_update = a_steady + kv["cycles"]*cycle
            record = dict(step=step, layer=layer, operator=value, context=context,
                          gpu_ticks=gpu[value], a_pim_attention_ticks=a_steady,
                          a_pim_including_kv_ticks=a_with_update, static_incentive=u,
                          baseline_pim_predicted_ticks=t_static, feedback_observations=0, eta=1.0)
            for rule in ("static", "prose_multiply", "algorithm1_subtract"):
                record[rule] = "pim" if feedback_score(rule, u, t_static, gpu[value], 1.0)>0 else "gpu"
            rows.append(record)
    if len(rows) != result["output_length"]*layers*2:
        raise ValueError("Missing measured GPU attention calls")
    if any(row[key] != "gpu" for row in rows
           for key in ("static", "prose_multiply", "algorithm1_subtract")):
        raise ValueError("A PIM selection would require causal observations and full-graph validation")
    store_csv(cases/"decisions.csv", rows)
    return rows


def fixture_replay(source, result, plan, hw):
    contract = read_json(C_CONFIG)["C_fixture"]
    params = dict(contract, mapping_entry_bytes=plan["atu_parameters"]["entry_bytes"])
    v = layouts_for(result, plan, hw)["v"]
    prefix = plan["input_length"]-1
    with np.load(source/"numerical.npz", allow_pickle=False) as all_values:
        data = all_values["v"][0].reshape(v.matrices, -1, v.rows)
    logical = np.zeros((v.matrices, v.rows, v.cols), np.float16)
    logical[:, :, :prefix] = data[:, :prefix].transpose(0, 2, 1)
    v.pack(logical)
    mapped = MappedValues(v, params["management_granularity_bytes"], prefix+1)
    price = FixtureCostModel(hw, params)
    mapped.verify(v.image, -1, "initial")
    passes = []
    work = Counter()
    timelines = {}
    for step in range(result["output_length"]):
        first = len(mapped.ledger.events)
        pos = prefix+step
        v.v_update(pos, data[:, pos])
        mapped.update(pos, data[:, pos])
        mapped.verify(v.image, step, "foreground_update")
        generation_at_read = mapped.fabric.active.generation
        if generation_at_read not in passes:
            img, _ = mapped.packed_image()
            if img.tobytes() != v.image.tobytes():
                raise ValueError("Active request would read the wrong V data")
            passes.append(generation_at_read)
        if step == params["trigger_after_token"]:
            mapped.prepare()
        if mapped.fabric.shadow is not None:
            mapped.fabric.copy_step(params["copy_chunk_words"])
            mapped.verify(v.image, step, "copy_chunk")
            if mapped.fabric.state == "ready":
                mapped.fabric.activate()
                mapped.verify(v.image, step, "activation")
        costs, units = price.incremental(mapped.ledger.events[first:])
        work.update(units)
        poll = hw.cost(8, 0, 4, 1, descriptor=False).upper_ticks
        costs["remap_sync"] = costs.get("remap_sync", 0) + poll
        timelines[step] = dict(step=step, generation_at_read=generation_at_read,
                               generation_after=mapped.fabric.active.generation,
                               original_frame=mapped.source_grain, spare_frame=mapped.target_grain,
                               costs=costs, work=units)
    if (mapped.fabric.completed_migrations != 1 or passes != [0, 1]
            or work["mirror_write_bytes"] <= 0
            or work["migration_read_bytes"] != mapped.grain_bytes
            or work["migration_write_bytes"] != mapped.grain_bytes):
        raise ValueError("Incomplete migration, shadow updates, or foreground consumption")
    return timelines, dict(
        parameters=params, copy_totals=dict(work), same_reserved_spare_bytes=v.physical_bytes,
        foreground_image_verified_both_generations=passes, fixture=mapped.summary(),
        hardware_scope="same-bank modeled copy, no new native address or bank-service result")


def store_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(stage, arm, acc, step_ticks, layers, batch, tick_hz, candidates=0, pim_calls=0):
    n = len(step_ticks)
    s = sum(step_ticks)/tick_hz
    if sum(acc.values()) != sum(step_ticks):
        raise ValueError(f"Exclusive {arm} components do not close")
    return dict(scope=stage, arm=arm, B=batch, O=n, layers=layers, modeled_ms=s*1000,
                step_us=s/n*1e6, per_output_token_us=s/(batch*n)*1e6,
                period_p95_us=float(np.quantile(step_ticks, .95, method="higher"))/tick_hz*1e6,
                max_step_us=max(step_ticks)/tick_hz*1e6, **{
                    "throughput_tokens_s":batch*n/s if layers==12 else "",
                    "attention_calls":candidates, "pim_attention_calls":pim_calls,
                    "gpu_compute_us":acc["gpu_compute"]/tick_hz*1e6,
                    "canonical_kv_us":acc["kv_update"]/tick_hz*1e6,
                    "dla_prepare_us":acc["dla"]/tick_hz*1e6,
                    "atu_exclusive_us":acc["atu"]/tick_hz*1e6,
                    "pim_kernel_including_upload_us":acc["pim_kernel_upload"]/tick_hz*1e6,
                    "transfer_us":acc["transfer"]/tick_hz*1e6,
                    "masked_merge_us":acc["masked_merge"]/tick_hz*1e6,
                    "fused_reduce_us":acc["fused_reduce"]/tick_hz*1e6,
                    "device_sync_us":acc["sync"]/tick_hz*1e6,
                    "scheduler_us":acc["scheduler"]/tick_hz*1e6,
                    "remap_build_us":acc["remap_build"]/tick_hz*1e6,
                    "remap_copy_us":acc["migration"]/tick_hz*1e6,
                    "remap_sync_us":acc["remap_sync"]/tick_hz*1e6,
                    "remap_mirror_us":acc["shadow_update"]/tick_hz*1e6,
                })


def fixed_pairs(native, result, plan, hw, events, remap):
    ms = []
    step_rows = []
    n = result["output_length"]
    cycle = hw.pim["cycle_ticks"]
    controls = (("fixed_DLA_link", "link-dla"),) if ("link-dla",0,"as") in native else (
        ("fixed_DLA_native", "stock-dla"), ("fixed_DLA_replay", "dla"))
    for arm, mode in (*controls, ("fixed_A", "stream-compact"),
                      ("fixed_A+C_fixture", "stream-compact")):
        times = []
        counts = Counter()
        for step in range(n):
            acc = Counter(events[step, "layer0_common"])
            for op in ("k", "v", "as", "av"):
                row = native[mode, step, op]
                prep = row["prep_cycles"]*cycle
                acc["atu" if mode=="stream-compact" else "dla"] += prep
                if op in NAMES:
                    parts = dict(pim_kernel_upload=row["kernel_cycles"]*cycle,
                                 transfer=row["readback_cycles"]*cycle)
                    acc["fused_reduce"] += row["reduction_ticks"]
                else:
                    parts = dict(transfer=(row["read_cycles"]+row["write_cycles"])*cycle,
                                 masked_merge=row["merge_cycles"]*cycle)
                acc.update(parts)
                sync = row["cycles"]*cycle - prep - sum(parts.values())
                if sync < 0:
                    raise ValueError("Native categories overlap unexpectedly")
                acc["sync"] += sync
            if arm == "fixed_A+C_fixture":
                acc.update(remap[step]["costs"])
            elapsed = sum(acc.values())
            times.append(elapsed)
            counts.update(acc)
            step_rows.append(dict(arm=arm, step=step, context=plan["input_length"]+step,
                                  decode_slice_ticks=elapsed))
        ms.append(metric("fixed_L0", arm, counts, times, 1, plan["batch"], hw.tick_hz, 2*n, 2*n))
    return ms, step_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--linked", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    work = study/("analysis-linked" if args.linked else "analysis")
    work.mkdir()
    profile = study/("native-linked" if args.linked else "native")
    manifest = read_json(profile/"manifest.json")
    validity = read_json(profile/"validation.json")
    plan = manifest["plan"]
    source = Path(manifest["source"])
    result = read_json(source/"result.json")
    hw = Hardware(ROOT/plan["hardware"])
    n = result["output_length"]
    if validity["matched_outputs"]!=2*n or not validity["source_layout_and_masks_match"]:
        raise ValueError("Missing validated native timing")
    for name, sha in manifest["trace_files_sha256"].items():
        if digest(source/name)!=sha:
            raise ValueError(f"Changed GPU capture file {name}")
    native = {}
    for item in records(profile/"native.csv"):
        key = item.pop("mode"), int(item.pop("step")), item.pop("operation")
        if key in native:
            raise ValueError("Duplicate raw timing")
        native[key] = {k:int(v) for k,v in item.items() if v}
    paise, baselines = baseline_receipts(source, plan, result)
    rows = natural_audit(native, source, paise, result, plan, hw, work)
    remap, fixture = fixture_replay(source, result, plan, hw)
    events = defaultdict(Counter)
    for row in records(source/"operators.csv"):
        if row["phase"] != "decode":
            continue
        step, layer = int(row["token"]), int(row["layer"])
        ticks = int(row["duration_ticks"])
        events[step, "full"][row["category"]] += ticks
        if layer==0 and row["name"] not in NAMES.values():
            events[step, "layer0_common"][row["category"]] += ticks
    if [sum(events[i,"full"].values()) for i in range(n)] != [
            int(row["duration_ticks"]) for row in records(source/"tokens.csv")]:
        raise ValueError("GPU trace categories do not close per token")
    out = []
    decision_cost = hw.cost(32, 8, 8, 1, descriptor=False).upper_ticks
    # Static routing is frozen. In B arms account for probing each AS/AV
    # decision even though none produces an observable PIM completion.
    for count in (16, n):
        for arm in ("GPU-only", "PAISE-auto", "A", "A+B", "A+C", "A+B+C"):
            counts = Counter()
            times = []
            for step in range(count):
                acc = Counter(events[step,"full"])
                if arm in ("A+B","A+B+C"):
                    acc["scheduler"] += decision_cost*result["model"]["layers"]*2
                times.append(sum(acc.values()))
                counts.update(acc)
            out.append(metric("native_GPU_base_and_trace_replay", arm, counts, times, 12,
                              plan["batch"], hw.tick_hz, count*24))
    fixed, stages = fixed_pairs(native, result, plan, hw, events, remap)
    out.extend(fixed)
    store_csv(work/"groups.csv", out)
    store_csv(work/"fixed-step-times.csv", stages)
    ingress = []
    modes = ("direct","link-dla","stream-compact") if args.linked else (
        "direct","dla","stock-dla","stream-compact")
    for mode in modes:
        for op in ("as","av"):
            items = [native[mode,i,op] for i in range(n)]
            ingress.append(dict(mode=mode, op=op, count=n,
                combined_query_us=sum(r["cycles"] for r in items)*hw.pim_cycle_ns/1000,
                normalized_vs_already_packed_direct=sum(r["cycles"] for r in items)/
                sum(native["direct",i,op]["cycles"] for i in range(n)),
                native_query_upload_bytes=native["dla",0,op]["grf_writes"]*32*n))
    store_csv(work/"query-paths.csv", ingress)
    write_json(work/"migration.json", dict(**fixture, by_step=list(remap.values())))
    write_json(work/"validation.json", dict(
        matched_real_GPU_prefix=baselines, native_replayed_outputs=validity["matched_outputs"],
        native_stock_vs_replay_cycles_equal=all(
            native["stock-dla",i,op]["cycles"]==native["dla",i,op]["cycles"]
            for i in range(n) for op in ("as","av","k","v")),
        native_stream_PIM_faster_than_GPU_count=sum(
            d["a_pim_attention_ticks"]<d["gpu_ticks"] for d in rows),
        native_stream_PIM_including_kv_faster_than_GPU_count=sum(
            d["a_pim_including_kv_ticks"]<d["gpu_ticks"] for d in rows),
        candidates=len(rows), observed_pim_samples=0,
        feedback_rule_status="both manuscript scores evaluated at eta=1; user choice pending",
        feedback_window_diagnostic=16, input_perturbation=0,
        C_status="same-bank V0 evidence only; formal layout pending",
        source_hashes={str(path):digest(path) for path in (
            Path(__file__), C_CONFIG, profile/"manifest.json",
            profile/"native.csv", profile/"validation.json", source/"operators.csv")},
        tick_hz=hw.tick_hz, decision_tick_cost=decision_cost,
        gpu_pim_explicit_link=args.linked, gpu_pim_link_GBs=hw.gpu["gpu_pim_bandwidth_GBs"],
        timing_scope="Exclusive time. Query transfer and MAC are one native kernel interval. "
                     "ATU producer in that interval is not added again.",
        independent_repetition="GPU-only and PAISE relative to first 16 steps; traced O32 ledger",
        arithmetic="fixed native q/p from GPU trace operands, no mixed-device autoregressive rerun"))
    print(work/"groups.csv")


if __name__ == "__main__":
    main()
