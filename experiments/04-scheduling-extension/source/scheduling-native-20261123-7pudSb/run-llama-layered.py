"""Layer-ordered full-shape, fixed-input paired decoder with live PIM queries."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic, thread_time_ns

import numpy as np

ROOT = Path("/home/lizr/projects/PAISE")
PROFILE = ROOT / "results/scheduling-scale-20261122-3B8ksf"
sys.path.insert(0, str(PROFILE))
from admission import Allocation, HARDWARE, Hardware, NAMES, SPECS, paise_reference, read_profiles
from paise.experiment import PaiseExecutor
from paise.model import FunctionalExecutor, KVCache, Transformer
from paise.statistics import Statistics
from paise.study_backend import StudyBackend
from verify_stages import check_orders

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util


def load_frozen():
    module_spec = importlib.util.spec_from_file_location("native_frozen_stage", PROFILE / "frozen-kv.py")
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("Missing verified prefix implementation")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return module


FROZEN = load_frozen()
PLANNER = FROZEN.helper("native_llama_planner", "choose-dual-prefix.py")
MODEL = "llama2_7b"
ARMS = ("manuscript-ema", "dual-prefix")
LAYER_CALLS = (
    "norm_attention", "qkv", "rope", "kv_update", "attention_scores", "attention_scale",
    "softmax", "attention_values", "projection", "residual_attention", "norm_ffn",
    "ffn_up", "ffn_gate", "silu_gate", "ffn_down", "residual_ffn",
)


def atomic_json(path, record):
    pending = path.with_suffix(".pending")
    with pending.open("w") as fp:
        json.dump(record, fp, indent=2, sort_keys=True)
        fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    pending.replace(path)


def fingerprint(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_state(path, prefill, a, b, state):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as fp:
        np.savez(fp, prefill=prefill, original=a, candidate=b, state=json.dumps(state))
        fp.flush()
        os.fsync(fp.fileno())
    pending.replace(path)


def open_state(path, config):
    with np.load(path) as fp:
        state = json.loads(fp["state"].item())
        if state["config"] != config:
            raise ValueError("Resume config differs from the verified receipt")
        return fp["prefill"], fp["original"], fp["candidate"], state


def parts(stats, begin):
    totals = Counter()
    cursor = begin
    for interval in stats.events:
        if cursor != interval["start_tick"]:
            raise ValueError("The exclusive timing ledger has a gap or overlap")
        totals[interval["category"]] += interval["duration_ticks"]
        cursor = interval["end_tick"]
    if cursor != stats.backend.now() or sum(totals.values()) != cursor - begin:
        raise ValueError("Exclusive timing ledger does not close")
    return dict(totals)


def gpu_edge_call(model, hw, args, stream, edge, start=0):
    """Use the standard GPU architectural costs for the two model boundaries."""
    backend = StudyBackend(hw, ROOT)
    stats = Statistics(backend)
    exe = PaiseExecutor(model.spec, hw, backend, stats, "gpu_only",
                       args.batch, args.context, "none", args.context + args.steps - 1)
    model.exec = exe
    outputs = []
    breakdown = []
    argmax = []
    for step in range(args.steps):
        exe.set_phase("decode", step)
        stats.events.clear()
        exe.calls.clear()
        tick = backend.now()
        if edge == "embedding":
            result = model.embed(stream[:, step:step+1], start + step)
            calls = ("embedding",)
            outputs.append(result)
        else:
            result = model.finish(stream[:, step:step+1])
            calls = ("norm_final", "lm_head", "argmax")
            argmax.append(result.argmax(-1)[:, 0].tolist())
            outputs.append(result)
        if tuple(row["name"] for row in exe.calls) != calls or not np.isfinite(result).all():
            raise ValueError("Incomplete model boundary or invalid output")
        breakdown.append(parts(stats, tick))
    model.exec = FunctionalExecutor()
    return np.concatenate(outputs, axis=1), breakdown, argmax


def prefill_layer(model, spec_one, args, hidden, layer):
    capacity = args.context + args.steps - 1
    cache = KVCache(spec_one, args.batch, capacity)
    reference = FunctionalExecutor()
    model.exec = reference
    # Use the same physical token order and causal mask as the original forward.
    result = np.empty_like(hidden)
    length = args.context - 1
    for start in range(0, length, args.chunk):
        end = min(start + args.chunk, length)
        result[:, start:end] = model.forward_layer(
            hidden[:, start:end], cache, layer, start, cache_layer=0)
        reference.calls.clear()
    cache.length = length
    model.last_attention.clear()
    if not np.isfinite(result).all() or not (np.any(cache.k) and np.any(cache.v)):
        raise ValueError("Invalid common prefill state")
    return cache, result


def make_admission(spec, hw, args):
    calibration = read_profiles(PROFILE / "native-llama")[(MODEL, args.batch, args.context)]
    if set(calibration) != {1280, 2048}:
        raise ValueError("Case does not have independently measured physical layouts")
    wide = calibration[2048]
    compact = calibration[1280]
    predictor = {
        NAMES[op]: dict(pim_ticks=wide[op].native,
                        runtime_ticks=wide[op].pim - wide[op].native + wide[op].mirror,
                        gpu_ticks=wide[op].gpu)
        for op in NAMES
    }
    # Match the existing shape-calibrated paper comparison when compiling the menu.
    # Native execution keeps the original GPU and PIM cost configuration.
    calibration_hw = Hardware(HARDWARE)
    calibration_hw.dla_model = None
    began = thread_time_ns()
    original, incentives = paise_reference(
        wide, calibration_hw, spec, args.batch, args.context, 2048)
    original_admission = thread_time_ns() - began
    if original.counts != (spec.layers, 0) or incentives[0] <= 0:
        raise ValueError("Native baseline expects the calibrated AS=PIM and AV=GPU route")
    if args.layers == spec.layers:
        as_route, av_route, as_layers, av_layers = PLANNER.select(
            calibration_hw, spec, args.batch, args.context, calibration,
            args.steps, True, NAMES)
        choice = (as_route.mode, av_route.mode, as_route.profile.capacity,
                  av_route.profile.capacity, as_layers, av_layers)
        if choice != ("prefix", "prefix", 1280, 1280, spec.layers, spec.layers):
            raise ValueError(f"The precompiled dual-prefix route does not win: {choice}")
        if as_route.active != tuple(range(args.steps)) or av_route.active != as_route.active:
            raise ValueError("The route decision varies over token positions")
    began = thread_time_ns()
    candidate = Allocation(tuple(compact[op] for op in NAMES), (spec.layers, spec.layers))
    if candidate.used_rows() > hw.pim["data_rows"] or args.context > 1280:
        raise ValueError("Frozen prefix will not fit in the actual row budget")
    prepared = {0: dict.fromkeys(NAMES.values(), "pim")}
    candidate_admission = thread_time_ns() - began
    return original, candidate, incentives, predictor, prepared, (original_admission, candidate_admission)


def layer_decode(model, spec_one, hw, args, cache, x, layer, arm, control):
    original, candidate, incentives, predictor, prepared, _ = control
    chosen = original if arm == ARMS[0] else candidate
    params = json.loads(FROZEN.full.BASELINE.read_text())["atu_parameters"]
    backend = StudyBackend(hw, ROOT, FROZEN.full.LIBRARY)
    stats = Statistics(backend)
    exe = None
    try:
        settings = dict(frontend="atu_forward", output_path="active", atu_parameters=params,
                        verify_pim=True)
        shared = (spec_one, hw, backend, stats, "paise", args.batch, args.context-1,
                  "as_av", cache.capacity)
        if arm == ARMS[0]:
            exe = FROZEN.full.CapacityExecutor(
                *shared, **settings, feedback_rule="algorithm1_subtract", feedback_smoothing=.8,
                feedback_window=8, native_profile=predictor)
            exe.static_scores = dict(zip(NAMES.values(), incentives, strict=True))
        else:
            exe = FROZEN.FrozenKVExecutor(*shared, **settings, prefix_tokens=args.context-1,
                                          read_only=NAMES.values())
        model.exec = exe
        xe = np.empty_like(x)
        planned = Allocation(chosen.profiles, tuple(int(layer < n) for n in chosen.counts))
        exe.load_plan(planned, cache, args.context)
        setup = parts(stats, 0)
        steps = []
        for step in range(args.steps):
            stats.events.clear()
            exe.calls.clear()
            begin = backend.now()
            count = exe.pim_reference_checks
            before = len(exe.feedback_rows)
            if arm == ARMS[0]:
                exe.next_token(step, args.context)
            else:
                exe.plan = prepared
                exe.set_phase("decode", step)
            start = args.context - 1 + step
            xe[:, step:step+1] = model.forward_layer(
                x[:, step:step+1], cache, layer, start, cache_layer=0)
            if tuple(row["name"] for row in exe.calls) != LAYER_CALLS:
                raise ValueError(f"Incomplete layer {layer} at step {step}")
            counts = exe.pim_reference_checks - count
            feedback = exe.feedback_rows[before:]
            expected = sum(row["resource"] == "pim" for row in feedback) if arm == ARMS[0] else 2
            if counts != expected or not np.isfinite(xe[:, step:step+1]).all():
                raise ValueError("Missing native query or nonfinite output")
            timing = parts(stats, begin)
            events = Counter()
            for interval in stats.events:
                events[interval["name"]] += interval["duration_ticks"]
            steps.append(dict(step=step, context=start+1, pim_checks=counts, timing=timing,
                              operations=dict(events), feedback=feedback))
            if (step + 1) % 8 == 0 or step + 1 == args.steps:
                print(f"DECODE {arm} layer={layer+1} step={step+1}/{args.steps}", flush=True)
        return xe, dict(setup=setup, steps=steps, pim_checks=exe.pim_reference_checks,
                        route_rows=planned.used_rows(), split_counts=dict(getattr(exe, "split_counts", {})))
    finally:
        model.exec = FunctionalExecutor()
        model.last_attention.clear()
        if exe is not None:
            exe._output.cache_clear()
            exe._query_profile.cache_clear()
        backend.close()


def finish(model, hw, args, profiles, state, original, candidate):
    ref, a_time, a_top = gpu_edge_call(model, hw, args, original, "output")
    new, b_time, b_top = gpu_edge_call(model, hw, args, candidate, "output")
    controls = profiles[-1]
    match = int(np.count_nonzero(np.array(a_top) == np.array(b_top)))
    out = {}
    for arm, final_ticks, control_ns in zip(ARMS, (a_time, b_time), controls, strict=True):
        quantities = Counter()
        for edge in [*state["embedding"], *final_ticks]:
            quantities.update(edge)
        checks = 0
        for layer in state["layers"]:
            receipt = layer[arm]
            checks += receipt["pim_checks"]
            quantities.update(receipt["setup"])
            for step in receipt["steps"]:
                quantities.update(step["timing"])
        total = sum(quantities.values())
        if arm == ARMS[1]:
            if checks != 2*args.layers*args.steps:
                raise ValueError("Incomplete candidate query coverage")
        out[arm] = dict(total_ticks=total, components_ticks=dict(quantities),
                        measured_admission_cpu_ns=control_ns,
                        serial_with_host_admission_ticks=total+round(control_ns * hw.tick_hz / 1e9),
                        native_checks=checks)
    old, new_arm = [out[arm]["serial_with_host_admission_ticks"] for arm in ARMS]
    return dict(status="passed", config=state["config"], tick_hz=hw.tick_hz,
                prefill_included_in_timing=False, fixed_input_full_layer_order=(args.layers == 32),
                original_order_equivalence="tested numerically on a reduced complete model",
                shared_input_sha256=state["input_sha256"], rows=profiles[1].used_rows(),
                output_tokens=args.batch*args.steps, argmax_identical=match,
                maximum_logit_delta=float(np.max(np.abs(ref.astype(np.float32)-new))),
                arms=out, speedup=old/new_arm, latency_reduction=1-new_arm/old)


def run(args):
    if not (args.batch == 8 and args.context == 1024 and
            1 <= args.layers <= 32 and 1 <= args.steps <= 100 and 1 <= args.chunk <= 128):
        raise ValueError("This driver runs the independently calibrated B8 C1024 shape")
    here = args.output.resolve()
    here.mkdir(parents=True, exist_ok=True)
    path = here / "last-complete-layer.npz"
    final = here / "comparison.json"
    if final.exists():
        raise FileExistsError(final)
    spec = SPECS[MODEL]
    spec_one = replace(spec, layers=1)
    hw = Hardware(HARDWARE)
    model = Transformer(spec, seed=args.weight_seed, cache_bytes=480_000_000)
    profiles = make_admission(spec, hw, args)
    setup = {key: getattr(args,key) for key in
             ("steps","batch","context","layers","seed","weight_seed","chunk")}
    locked = [FROZEN.full.LIBRARY, FROZEN.full.BASELINE, HARDWARE,
              ROOT / "src/paise/model.py", Path(__file__), PROFILE / "frozen-kv.py",
              PROFILE / "choose-dual-prefix.py"]
    setup["sha256"] = {file.name:fingerprint(file) for file in locked}
    started = monotonic()
    print(f"ADMISSION original={profiles[0].counts} candidate={profiles[1].counts} "
          f"planned_full_layers={args.layers}", flush=True)
    if path.exists():
        prefix, a, b, state = open_state(path, setup)
        for row in state["layers"]:
            audit = here / f"layer-{row['layer']+1:02d}.json"
            if not audit.exists():
                atomic_json(audit, row)
            elif json.loads(audit.read_text()) != row:
                raise ValueError("Layer receipt and activation checkpoint disagree")
        print(f"RESUMED layers={len(state['layers'])}", flush=True)
    else:
        if any(here.glob("layer-*.json")):
            raise ValueError("Missing verified activation checkpoint")
        rng = np.random.default_rng(args.seed)
        tokens = rng.integers(spec.vocab, size=(args.batch, args.context+args.steps-1), dtype=np.int32)
        bound = args.context-1
        prefix = model.embed(tokens[:, :bound], 0)
        a, embedding, _ = gpu_edge_call(model, hw, args, tokens[:, bound:], "embedding", start=bound)
        b = a.copy()
        state = dict(config=setup, input_sha256=FROZEN.full.digest(tokens),
                     embedding=embedding, layers=[])
        save_state(path, prefix, a, b, state)
        print(f"INITIAL paired_input={state['input_sha256']}", flush=True)
    bound = args.context-1
    if (prefix.shape != (args.batch,bound,spec.hidden) or
            a.shape != (args.batch,args.steps,spec.hidden) or b.shape != a.shape or
            any(row["layer"] != layer for layer,row in enumerate(state["layers"]))):
        raise ValueError("Incomplete saved workload")
    for layer in range(len(state["layers"]), args.layers):
        begin = monotonic()
        cache, next_prefix = prefill_layer(model, spec_one, args, prefix, layer)
        print(f"PREFILL layer={layer+1}/{args.layers} wall={monotonic()-begin:.1f}s", flush=True)
        initial_k = cache.k.copy()
        initial_v = cache.v.copy()
        order = (0,1) if (layer + args.seed) % 2 == 0 else (1,0)
        outputs = [a,b]
        receipt = dict(layer=layer, order=[ARMS[i] for i in order],
                       prefix_sha256=FROZEN.full.digest(initial_k, initial_v))
        for i in order:
            np.copyto(cache.k, initial_k)
            np.copyto(cache.v, initial_v)
            outputs[i], receipt[ARMS[i]] = layer_decode(model, spec_one, hw, args, cache,
                                                         outputs[i], layer, ARMS[i], profiles)
        state["layers"].append(receipt)
        prefix = next_prefix
        a,b = outputs
        save_state(path, prefix, a, b, state)
        atomic_json(here / f"layer-{layer+1:02d}.json", receipt)
        del cache, initial_k, initial_v
        print(f"PAIRED layer={layer+1}/{args.layers} wall={monotonic()-begin:.1f}s", flush=True)
    result = finish(model, hw, args, profiles, state, a, b)
    result["host_wall_seconds_this_execution"] = monotonic()-started
    atomic_json(final, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-order", action="store_true")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--seed", type=int, default=77314)
    parser.add_argument("--weight-seed", type=int, default=62024)
    args = parser.parse_args()
    if args.test_order:
        check_orders()
    elif args.output is not None:
        run(args)
    else:
        parser.error("Choose --test-order or provide an --output path")

