"""Full-width fixed-input Llama2 numerical graph with witnessed hybrid timing."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from functools import lru_cache
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from runpy import run_path
import sys
from time import monotonic, thread_time_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "exact-layer-replay"))
from host_linear_cache import LinearConversions
import llama_layer_replay as layer_replay
from packed_replay import MODULE
from paise.ablation_reviewer import packed_attention
from paise.active_output import AttentionOutput
from paise.atu_streaming import streamed_input

driver = layer_replay.driver
FROZEN = layer_replay.FROZEN
NAMES = driver["NAMES"]
ARMS = ("manuscript-ema", "hybrid")
FP, DIGEST = driver["fingerprint"], FROZEN.full.digest
SEEDS = (93611, 93629)
WEIGHT_SEED = 62024
HARDWARE = driver["HARDWARE"]
OUT = HERE / "llama-c1024-r200-graphs"
ENDPOINTS = HERE / "llama-c1024-r200-endpoints"
BATCH, CONTEXT, STEPS, DEPTH = 8, 1024, 200, 32

NATIVE_EVENTS = {f"{op}.{phase}" for op in ("as", "av")
                 for phase in ("align", "kernel", "pim_read", "link_return")}
NATIVE_EVENTS |= {f"kv.k.{phase}" for phase in ("wait", "rmw_read", "merge", "write")}


def load(path):
    return json.loads(path.read_text())


class EndpointReplay:
    """Tag sampled native phase durations and optionally cross-check the SIMD path."""

    def __init__(self, *args, verify_packed=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.verify_packed = verify_packed

    @lru_cache(maxsize=2)
    def _output(self, name, context):
        # Only the current AS geometry and the immutable AV geometry are reused.
        return AttentionOutput.from_layout(self.layouts[0, name], context)

    def recorded_event(self, name, category, layer, ticks):
        start = self.backend.now()
        self.backend.elapse(ticks)
        self.stats.record(name, category, layer, start, self.backend.now(),
                          timing_source="independent native phase envelope")

    def _pim_attention(self, name, layer, cache, operand):
        out = super()._pim_attention(name, layer, cache, operand)
        if self.verify_packed:
            layout = self.layouts[layer, name]
            as_op = name == NAMES["AS"]
            live = cache.shape[2]
            cols = layout.cols if as_op else live
            vector = operand[:, :, 0, :].reshape(layout.matrices, cols)
            expected = packed_attention(layout, streamed_input(layout, vector, cols),
                                        live if as_op else None)
            if expected.tobytes() != out.tobytes():
                raise ValueError(f"Packed arithmetic mismatch for {name}, C{live}")
        return out


class Original(EndpointReplay, layer_replay.OriginalReplay):
    pass


class Hybrid(EndpointReplay, layer_replay.FrozenReplay):
    pass


def receipts(native, contexts, seeds):
    paths = [native / f"seed-{seed}-context-{c}.json" for seed in seeds for c in contexts]
    rows = [load(p) for p in paths]
    expected = [(seed, c) for seed in seeds for c in contexts]
    if [(r["seed"], r["context"]) for r in rows] != expected:
        raise ValueError("Native position and input receipts do not match the required sample grid")
    for r in rows:
        for key, q in (("original", 1), ("mixed", 2)):
            arm = r[key]
            if (arm["queries"] != q or sum(arm["operations"].values()) != arm["attention_and_canonical_ticks"]
                    or sum(arm["timing"].values()) != arm["attention_and_canonical_ticks"]
                    or any(v < 0 for v in arm["operations"].values())):
                raise ValueError(f"Bad native event coverage at {r['seed']} C{r['context']}")
        if (r["original"]["feedback"][0]["resource"] != "pim" or
                not all(k in r["mixed"]["operations"] for k in ("kv.k.write", "av.kernel", "av.suffix"))):
            raise ValueError("The native sample does not exercise the required route")
    return rows, paths


def envelope(rows, initial, steps):
    """Hold GPU work live and replace only native update/query timing."""
    out = {}
    for arm, key, select in ((ARMS[0], "original", min), (ARMS[1], "mixed", max)):
        all_ops = [r[key]["operations"] for r in rows]
        first_setup = [r[key]["setup_ticks"] for r in rows if r["context"] == initial]
        if not first_setup:
            raise ValueError("A cold request needs measured layout at its initial context")
        ops = {k: select(o.get(k, 0) for o in all_ops) for k in sorted(NATIVE_EVENTS)}
        if ops["as.kernel"] <= 0 or (arm == ARMS[1] and ops["av.kernel"] <= 0):
            raise ValueError("The sampled envelope has no measured PIM kernel")
        setup = {k: select(o.get(k, 0) for o in first_setup) for k in ("transfer", "sync")}
        out[arm] = dict(steps=[{"operations": ops}] * steps, setup=setup)
    return out


def context_prior():
    native = run_path(str(HERE / "run-llama-hybrid-endpoints.py"))
    summary = load(ENDPOINTS / "summary.json")
    rows, paths = receipts(ENDPOINTS, native["CONTEXTS"], native["SEEDS"])
    if (summary["status"] != "passed" or summary["endpoint_samples"] != len(rows)
            or summary["raw_native_queries"] != 3 * len(rows)
            or summary["hardware_sha256"] != FP(HARDWARE)
            or summary["backend_sha256"] != FP(HERE / "fast-host-build/libpaise_study.so")):
        raise ValueError("Native endpoint summary does not bind the complete hardware sample")
    spec, hw, picker, old, new, _, predictor, incentives = native["calibration"]()
    reference = driver["Hardware"](HARDWARE)
    reference.dla_model = None
    calibration = driver["read_profiles"](driver["PROFILE"] / "native-llama")[(spec.name, BATCH, CONTEXT)]
    a, v, n_a, n_v = picker.select(reference, spec, BATCH, CONTEXT, calibration, STEPS, True, NAMES)
    if (a.mode, v.mode, a.profile, v.profile, n_a, n_v) != ("whole", "prefix", *new.profiles, DEPTH, DEPTH):
        raise ValueError("Compiled graph route and native hybrid profiles differ")
    if a.active != tuple(range(STEPS)) or v.active != a.active:
        raise ValueError("The compile result does not use both operators at every position")
    if max(old.used_rows(), new.used_rows()) * DEPTH > hw.pim["data_rows"]:
        raise ValueError("The complete model would overflow physical PIM rows")
    for layout in (old, new):
        if any(profile.capacity < CONTEXT + STEPS - 1
               for profile, count in zip(layout.profiles, layout.counts, strict=True) if count):
            raise ValueError("Whole K or frozen V allocation is too small")
    identity = {p.name: FP(p) for p in (
        *paths, ENDPOINTS / "summary.json", Path(__file__), Path(layer_replay.__file__), MODULE,
        HARDWARE, Path(FROZEN.__file__), Path(driver["PaiseExecutor"].__init__.__code__.co_filename),
        Path(driver["Transformer"].forward_layer.__code__.co_filename))}
    return spec, hw, (old, new, predictor, incentives), envelope(rows, CONTEXT, STEPS), identity


def append(total, phases):
    total.update(phases)


def prefill(model, hw, spec_one, args, hidden, layer):
    backend = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](backend)
    capacity = args.context + args.steps - 1
    exe = driver["PaiseExecutor"](spec_one, hw, backend, stats, "gpu_only",
                                  args.batch, args.context, "none", capacity)
    model.exec = exe
    cache = driver["KVCache"](spec_one, args.batch, capacity)
    result = np.empty_like(hidden)
    phases = Counter()
    try:
        exe.set_phase("prefill")
        for start in range(0, args.context - 1, args.chunk):
            stop = min(start + args.chunk, args.context - 1)
            stats.events.clear()
            exe.calls.clear()
            begin = backend.now()
            result[:, start:stop] = model.forward_layer(
                hidden[:, start:stop], cache, layer, start, cache_layer=0)
            if tuple(row["name"] for row in exe.calls) != driver["LAYER_CALLS"]:
                raise ValueError("Incomplete prefill layer")
            append(phases, driver["parts"](stats, begin))
        cache.length = args.context - 1
        if not np.isfinite(result).all() or not (np.any(cache.k) and np.any(cache.v)):
            raise ValueError("Invalid common prefill")
        return cache, result, dict(phases)
    finally:
        model.last_attention.clear()
        model.exec = driver["FunctionalExecutor"]()
        backend.close()


def decode(model, spec, hw, args, cache, x, layer, arm, plan, timing, *, verify=False):
    old, new, predictor, incentives = plan
    backend = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](backend)
    shared = (spec, hw, backend, stats, "paise", args.batch, args.context-1, "as_av", cache.capacity)
    settings = dict(frontend="atu_forward", output_path="active", verify_pim=False,
                    atu_parameters=load(FROZEN.full.BASELINE)["atu_parameters"],
                    native_trace=timing, verify_packed=verify)
    if arm == ARMS[0]:
        exe = Original(*shared, **settings, feedback_rule="algorithm1_subtract",
                       feedback_smoothing=.8, feedback_window=8, native_profile=predictor)
        exe.static_scores = dict(zip(NAMES.values(), incentives, strict=True))
        layout = old
    else:
        exe = Hybrid(*shared, **settings, prefix_tokens=args.context-1, read_only=(NAMES["AV"],))
        layout = new
    model.exec = exe
    try:
        exe.load_plan(layout, cache, args.context)
        for category, duration in timing["setup"].items():
            if duration:
                exe.recorded_event("native.initial." + category, category, -1, duration)
        setup = driver["parts"](stats, 0)
        phases = Counter()
        result = np.empty_like(x)
        minimum_score = None
        for step in range(args.steps):
            stats.events.clear()
            exe.calls.clear()
            begin = backend.now()
            before = exe.packed_queries
            exe.next_token(step, args.context)
            start = args.context + step - 1
            result[:, step:step+1] = model.forward_layer(x[:, step:step+1], cache, layer,
                                                         start, cache_layer=0)
            observed = tuple(e["name"] for e in exe.calls)
            context = tuple(e["shape"][2] for e in exe.calls if e["name"] in NAMES.values())
            if (observed != driver["LAYER_CALLS"] or context != (start+1, start+1)
                    or exe.packed_queries - before != (1 if arm == ARMS[0] else 2)):
                raise ValueError(f"Incomplete paired graph at layer {layer+1} {arm} step {step+1}")
            if sum(e["name"] == "kv.k.write" for e in stats.events) != 1:
                raise ValueError("Whole AS requires a priced K mirror update")
            if any(e["name"].startswith(("kv.v.", "as.suffix")) for e in stats.events):
                raise ValueError("Frozen V was written or whole AS unexpectedly split")
            if arm == ARMS[0]:
                row = exe.feedback_rows[-1]
                score = row["corrected_incentive_ticks"]
                if row["token"] != step or row["resource"] != "pim" or score <= 0:
                    raise ValueError("Sample replay does not preserve a legal original EMA placement")
                minimum_score = score if minimum_score is None else min(minimum_score, score)
            append(phases, driver["parts"](stats, begin))
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite paired layer output")
        return result, dict(device_phases=dict(phases), layout_phases=setup, packed_queries=exe.packed_queries,
                            resident_rows=layout.used_rows(), minimum_ema_score=minimum_score)
    finally:
        model.exec = driver["FunctionalExecutor"]()
        model.last_attention.clear()
        exe._output.cache_clear()
        exe._query_profile.cache_clear()
        backend.close()


def prompt_kv_digest(cache, length):
    fingerprint = hashlib.sha256()
    for tensor in (cache.k, cache.v):
        for batch in tensor[0]:
            for head in batch:
                fingerprint.update(memoryview(head[:length]).cast("B"))
    return fingerprint.hexdigest()


def final_logits(model, hw, args, streams):
    """Check the LM head with bounded host memory and retain actual device prices."""
    backend = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](backend)
    exe = driver["PaiseExecutor"](model.spec, hw, backend, stats, "gpu_only",
                                  args.batch, args.context, "none", args.context+args.steps-1)
    model.exec = exe
    phases = {arm: Counter() for arm in ARMS}
    hashes = {arm: hashlib.sha256() for arm in ARMS}
    matching = 0
    maximum = 0.
    try:
        for step in range(args.steps):
            tensors = []
            for arm, stream in zip(ARMS, streams, strict=True):
                exe.set_phase("decode", step)
                stats.events.clear()
                exe.calls.clear()
                start = backend.now()
                logits = model.finish(stream[:, step:step+1])
                if (logits.shape != (args.batch, 1, model.spec.vocab) or not np.isfinite(logits).all()
                        or tuple(e["name"] for e in exe.calls) != ("norm_final", "lm_head", "argmax")):
                    raise ValueError("Incomplete final vocabulary graph")
                append(phases[arm], driver["parts"](stats, start))
                hashes[arm].update(memoryview(np.ascontiguousarray(logits)).cast("B"))
                tensors.append(logits)
            matching += int(np.sum(tensors[0].argmax(axis=-1) == tensors[1].argmax(axis=-1)))
            maximum = max(maximum, float(np.max(np.abs(tensors[0].astype(np.float32)
                                                       - tensors[1].astype(np.float32)))))
        return phases, {arm: h.hexdigest() for arm, h in hashes.items()}, matching, maximum
    finally:
        model.exec = driver["FunctionalExecutor"]()
        backend.close()


def embed(model, hw, args, tokens):
    runtime = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](runtime)
    exe = driver["PaiseExecutor"](model.spec, hw, runtime, stats, "gpu_only",
                                  args.batch, args.context, "none", args.context+args.steps-1)
    model.exec = exe
    try:
        exe.set_phase("prefill")
        prompt = model.embed(tokens[:, :args.context-1], 0)
        common = driver["parts"](stats, 0)
    finally:
        model.exec = driver["FunctionalExecutor"]()
        runtime.close()
    decode_input, phases, _ = driver["gpu_edge_call"](
        model, hw, args, tokens[:, args.context-1:], "embedding", start=args.context-1)
    cost = Counter()
    for x in phases:
        append(cost, x)
    return prompt, decode_input, common, dict(cost)


def feature_summary(model, hw, args, state, streams, pressure):
    final, logits, equal, maximum = final_logits(model, hw, args, streams)
    prefill_total = Counter(state["embedding_prompt"])
    for r in state["layers"]:
        append(prefill_total, r["prompt_phases"])
    boundary = run_path(str(HERE / "audit-request-boundary.py"))
    reference = boundary["common_prompt"](model.spec.name, args.batch, args.context, "recorded_graph")
    if sum(prefill_total.values()) != reference["total_ticks"]:
        raise ValueError("Instrumented prompt and the independently checked prompt timing model disagree")
    totals = {}
    for arm in ARMS:
        decode = Counter(state["embedding_decode"])
        append(decode, final[arm])
        layout = Counter()
        checks = 0
        for row in state["layers"]:
            append(decode, row[arm]["device_phases"])
            append(layout, row[arm]["layout_phases"])
            checks += row[arm]["packed_queries"]
        expected = (1 if arm == ARMS[0] else 2) * args.steps * args.layers
        if checks != expected:
            raise ValueError("Missing packed query execution")
        control = round(pressure * hw.tick_hz / 1e9) if arm == ARMS[1] else 0
        totals[arm] = dict(layout_phases=dict(layout), decode_phases=dict(decode),
                           executed_packed_queries=checks, host_pressure_ticks=control,
                           request_ticks=sum(prefill_total.values())+sum(decode.values())+sum(layout.values())+control)
    old, new = (totals[k]["request_ticks"] for k in ARMS)
    paise = old - totals[ARMS[0]]["decode_phases"].get("scheduler", 0)
    return dict(status="passed", model="llama2_7b", weights="seeded full-size numerical Llama2 architecture",
                input_kind="paired fixed vocabulary-valid input positions", seed=args.seed,
                batch=args.batch, context=args.context, layers=args.layers, steps=args.steps,
                output_positions_per_arm=args.batch*args.steps, input_sha256=state["input_sha256"],
                timing_scope="Full numerical graph plus GPU architecture pricing and sampled native phase timings",
                timing_envelope=dict(original="minimum per native phase", candidate="maximum per native phase"),
                counters=totals, prefill_phases=dict(prefill_total), reconstructed_paise_request_ticks=paise,
                candidate_request_normalized_to_paise=new/paise, request_reduction=1-new/old,
                meets_five_percent_request_target=1-new/old>=.05, host_pressure_ns=pressure,
                original_scheduler_ticks_included=True, added_online_probe_ticks=0,
                argmax_matching=equal, max_logit_delta=maximum, logits_sha256=logits,
                tick_hz=hw.tick_hz, native_sample_sources=state["config"]["sources"])


def run(seed, output):
    spec, hw, plan, timing, sources = context_prior()
    args = Namespace(batch=BATCH, context=CONTEXT, steps=STEPS, chunk=64, seed=seed, layers=DEPTH)
    expected = OUT / f"seed-{seed}"
    if output.resolve() != expected or (output / "comparison.json").is_file():
        raise ValueError("Expected a distinct incomplete paired output below the long-graph directory")
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / "last-complete-layer.npz"
    config = dict(sources=sources, shape=vars(args), weight_seed=WEIGHT_SEED)
    tokens = np.random.default_rng(seed).integers(spec.vocab, size=(BATCH, CONTEXT+STEPS-1), dtype=np.int32)
    model = driver["Transformer"](spec, seed=WEIGHT_SEED, cache_bytes=480_000_000)
    if state_file.is_file():
        prompt, old, new, state = driver["open_state"](state_file, config)
        if state["input_sha256"] != DIGEST(tokens):
            raise ValueError("Input changed across resume")
    else:
        prompt, old, common, initial = embed(model, hw, args, tokens)
        new = old.copy()
        state = dict(config=config, layers=[], input_sha256=DIGEST(tokens),
                     embedding_prompt=common, embedding_decode=initial)
    for i, record in enumerate(state["layers"], 1):
        disk = output / f"layer-{i:02d}.json"
        if record["layer"] != i or (disk.exists() and load(disk) != record):
            raise ValueError("Existing layer record disagrees with the resume checkpoint")
        if not disk.exists():
            driver["atomic_json"](disk, record)
    if (prompt.shape != (BATCH, CONTEXT-1, spec.hidden)
            or old.shape != (BATCH, STEPS, spec.hidden) or new.shape != old.shape):
        raise ValueError("Invalid resume activation shapes")
    spec_one = replace(spec, layers=1)
    conversions = LinearConversions()
    with conversions.install():
        for layer in range(len(state["layers"]), DEPTH):
            conversions.clear()
            start = monotonic()
            cache, prompt, common = prefill(model, hw, spec_one, args, prompt, layer)
            print(f"LONG_PREFILL seed={seed} layer={layer+1} wall={monotonic()-start:.2f}", flush=True)
            prefix = args.context - 1
            initial_sha = prompt_kv_digest(cache, prefix)
            record = dict(layer=layer+1, prompt_phases=common, shared_layer_kv_sha256=initial_sha)
            updated = [old, new]
            for i in ((0,1) if (seed+layer)%2 == 0 else (1,0)):
                # Each decode rewrites its suffix before exposing it to attention.
                cache.length = prefix
                arm = ARMS[i]
                updated[i], record[arm] = decode(model, spec_one, hw, args, cache, updated[i],
                                                 layer, arm, plan, timing[arm])
                if prompt_kv_digest(cache, prefix) != initial_sha:
                    raise ValueError("A route mutated the common canonical KV prefix")
                print(f"LONG_ARM seed={seed} layer={layer+1} arm={arm} positions={STEPS}", flush=True)
            old, new = updated
            record["activation_sha256"] = [DIGEST(x) for x in (prompt, old, new)]
            state["layers"].append(record)
            driver["save_state"](state_file, prompt, old, new, state)
            driver["atomic_json"](output / f"layer-{layer+1:02d}.json", record)
            del cache
            print(f"LONG_REPLAY seed={seed} layer={layer+1}/{DEPTH} wall={monotonic()-start:.2f}", flush=True)
        conversions.clear()
        pressure = load(HERE / "request-boundary/request-boundary.json")["candidate_stress_control_ns"]
        summary = feature_summary(model, hw, args, state, (old, new), pressure)
    driver["atomic_json"](output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def smoke(output):
    paths = sorted(ENDPOINTS.glob("seed-*-context-1024.json"))
    if not paths:
        raise ValueError("A real cold-timing witness is required for the small integration check")
    row = load(paths[0])
    timing = envelope([row], CONTEXT, 3)
    spec = replace(driver["SPECS"]["llama2_7b"], layers=2, hidden=256, heads=2,
                   intermediate=688, vocab=1024)
    one = replace(spec, layers=1)
    hw = driver["Hardware"](HARDWARE)
    args = Namespace(batch=2, context=129, steps=3, chunk=64, layers=2, seed=93659)
    profiles = []
    for op in NAMES:
        layout = FROZEN.layout_for(op, one, hw, args.batch, 256)
        profiles.append(FROZEN.Profile(capacity=256, rows=layout.span_rows, gpu=1, pim=1,
                                       core=1, native=1, mirror=1, load=1, setup=1))
    plans = [driver["Allocation"](tuple(profiles), counts) for counts in ((1, 0), (1, 1))]
    predictor = {n: dict(pim_ticks=75_000_000, runtime_ticks=1, gpu_ticks=90_000_000)
                 for n in NAMES.values()}
    plan = (*plans, predictor, (10**12, 0))
    seq = np.random.default_rng(args.seed).integers(spec.vocab,
                                                  size=(args.batch,args.context+args.steps-1), dtype=np.int32)
    model = driver["Transformer"](spec, seed=WEIGHT_SEED)
    prompt, old, embedding, dec = embed(model, hw, args, seq)
    new = old.copy()
    totals = Counter()
    checked = []
    for layer in range(args.layers):
        cache, hidden, common = prefill(model, hw, one, args, prompt, layer)
        ref_cache, ref_hidden = driver["prefill_layer"](model, one, args, prompt, layer)
        if DIGEST(hidden, cache.k, cache.v) != DIGEST(ref_hidden, ref_cache.k, ref_cache.v):
            raise ValueError("Instrumented and independent prefill paths disagree")
        append(totals, common)
        prefix = args.context - 1
        initial_sha = prompt_kv_digest(cache, prefix)
        old, p0 = decode(model, one, hw, args, cache, old, layer, ARMS[0], plan, timing[ARMS[0]], verify=True)
        if prompt_kv_digest(cache, prefix) != initial_sha:
            raise ValueError("Original route mutated the common prefix")
        for tensor in (cache.k, cache.v):
            tensor[..., prefix:, :] = np.nan
        cache.length = prefix
        new, p1 = decode(model, one, hw, args, cache, new, layer, ARMS[1], plan, timing[ARMS[1]], verify=True)
        if prompt_kv_digest(cache, prefix) != initial_sha:
            raise ValueError("Hybrid route mutated the common prefix")
        prompt = hidden
        checked.append({ARMS[0]: p0["packed_queries"], ARMS[1]: p1["packed_queries"]})
    _, hashes, equal, maximum = final_logits(model, hw, args, (old, new))
    if checked != [{ARMS[0]: 3, ARMS[1]: 6}]*2:
        raise ValueError("Wrong smoke query coverage")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(status="passed", scope="Two-layer small integration check, no performance metric",
                  request_positions_per_arm=6, independent_prefill_bitwise_match=True,
                  valid_with_nan_in_uncommitted_suffix=True,
                  packed_queries_bitwise_to_python=checked, two_logit_hashes=hashes, argmax_matching=equal,
                  max_logit_delta=maximum, native_event_sample_sha256=FP(paths[0]))
    driver["atomic_json"](output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    if opts.smoke:
        smoke(opts.out)
    elif opts.seed is not None:
        run(opts.seed, opts.out)
    else:
        parser.error("--seed is required for a full graph")

