"""Probe the long-context whole-AS and frozen-AV route on paired native data."""
from collections import Counter
from dataclasses import replace
import csv
from hashlib import file_digest
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from paise.model import KVCache, softmax
from paise.statistics import Statistics
from paise.study_backend import StudyBackend

HERE = Path(__file__).resolve().parent
WORK = run_path(str(HERE / "run-llama-layered.py"))
B, C, R = 8, 1024, 200
CONTEXTS = (1024, 1123, 1223)
SEEDS = (93483, 93503)
OUT = HERE / "llama-c1024-r200-endpoints"


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def input_tensors(spec, seed):
    rng = np.random.default_rng(seed)
    shape = (B, spec.heads, CONTEXTS[-1], spec.head_dim)
    return [(rng.standard_normal(shape, dtype=np.float32) * .125).astype(np.float16)
            for _ in range(3)]


def endpoint(spec, hw, binary, live, arrays, plan, original, tuning, predictor, incentives):
    frozen = WORK["FROZEN"]
    names = WORK["NAMES"]
    backend = StudyBackend(hw, WORK["ROOT"], binary)
    stats = Statistics(backend)
    cache = KVCache(spec, B, live)
    try:
        settings = dict(frontend="atu_forward", output_path="active",
                        atu_parameters=tuning, verify_pim=True)
        args = (spec, hw, backend, stats, "paise", B, C-1, "as_av", live)
        if original:
            exe = frozen.full.CapacityExecutor(
                *args, **settings, feedback_rule="algorithm1_subtract",
                feedback_smoothing=.8, feedback_window=8, native_profile=predictor)
            exe.static_scores = dict(zip(names.values(), incentives, strict=True))
        else:
            exe = frozen.FrozenKVExecutor(*args, **settings, prefix_tokens=C-1,
                                          read_only=(names["AV"],))
        k, v, q = arrays
        cache.length = live - 1
        cache.k[0, ...,:live-1,:] = k[...,:live-1,:]
        # Only the immutable prefix belongs in the candidate V replica.
        v_loaded = live - 1 if original else C - 1
        cache.v[0, ...,:v_loaded,:] = v[...,:v_loaded,:]
        exe.load_plan(plan, cache, live)
        setup = WORK["parts"](stats, 0)
        cache.v[0,...,v_loaded:live-1,:] = v[...,v_loaded:live-1,:]
        end_key = k[...,live-1:live,:]
        end_value = v[...,live-1:live,:]
        all_k, all_v = cache.write(0, end_key, end_value, live-1)
        query = q[...,live-1:live,:]
        exe.next_token(live - C, C)
        begin = backend.now()
        stats.events.clear()
        exe.kv_update(0, end_key, end_value, live-1, cache)
        actual = exe.scores(0, all_k, query)
        reference = np.einsum("bhsd,bhtd->bhts",all_k.astype(np.float32),
                              query.astype(np.float32),optimize=True)
        probs = softmax((actual.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                        np.ones((1,1,1,live),dtype=bool))
        agg = exe.values(0, all_v, probs)
        ref_agg = np.einsum("bhts,bhsd->bhtd",probs.astype(np.float32),
                            all_v.astype(np.float32),optimize=True)
        assert np.allclose(actual, reference, atol=.004, rtol=.02)
        assert np.allclose(agg, ref_agg, atol=.004, rtol=.02)
        assert np.allclose(probs.sum(-1,dtype=np.float32), 1., atol=.002)
        operations = Counter()
        for e in stats.events:
            operations[e["name"]] += e["duration_ticks"]
        assert "kv.k.write" in operations and not any(k.startswith("kv.v.") for k in operations)
        assert not any(k.startswith("as.suffix") for k in operations)
        assert ("av.suffix" in operations) == (not original)
        assert exe.pim_reference_checks == (1 if original else 2)
        if original:
            assert len(exe.feedback_rows) == 1 and exe.feedback_rows[0]["resource"] == "pim"
        parts = WORK["parts"](stats, begin)
        return dict(setup_ticks=setup, attention_and_canonical_ticks=sum(parts.values()),
                    timing=parts, operations=dict(operations), queries=exe.pim_reference_checks,
                    as_max_error=float(np.max(np.abs(actual.astype(np.float32)-reference))),
                    av_max_error=float(np.max(np.abs(agg.astype(np.float32)-ref_agg))),
                    feedback=exe.feedback_rows)
    finally:
        backend.close()


def calibration():
    spec = WORK["SPECS"]["llama2_7b"]
    hardware = WORK["HARDWARE"]
    hw = WORK["Hardware"](hardware)
    reference_hw = WORK["Hardware"](hardware)
    reference_hw.dla_model = None
    prior = WORK["read_profiles"](WORK["PROFILE"] / "native-llama")[("llama2_7b", B, C)]
    tape = WORK["read_profiles"](WORK["PROFILE"] / "native-llama-holdout")[("llama2_7b", B, C)]
    assert prior[1280]["seed"] != tape[1280]["seed"]
    assert prior[1280]["input_sha256"] != tape[1280]["input_sha256"]
    original, incentives = WORK["paise_reference"](prior[2048], reference_hw, spec, B, C, 2048)
    picker = WORK["PLANNER"]
    a, v, n_a, n_v = picker.select(reference_hw, spec, B, C, prior, R, True, WORK["NAMES"])
    assert original.counts == (32, 0) and (a.mode, v.mode, n_a, n_v) == ("whole", "prefix", 32, 32)
    assert (a.profile.capacity,v.profile.capacity) == (1280,1280) and CONTEXTS[-1] == C+R-1
    new = WORK["Allocation"]((a.profile,v.profile), (1,1))
    old = WORK["Allocation"](original.profiles, (1,0))
    predictor = {
        WORK["NAMES"][op]: dict(pim_ticks=prior[2048][op].native,
                               runtime_ticks=prior[2048][op].pim-prior[2048][op].native+prior[2048][op].mirror,
                               gpu_ticks=prior[2048][op].gpu)
        for op in WORK["NAMES"]
    }
    assert new.used_rows()*32 <= hw.pim["data_rows"]
    return spec, hw, picker, old, new, tape, predictor, incentives


def reconcile(live, hw, spec, picker, tape, original, mixed):
    canonical = tape[2048]["canonical_kv_ticks"]
    assert canonical == tape[1280]["canonical_kv_ticks"]
    base_whole, new_whole, old_v = tape[2048]["AS"], tape[1280]["AS"], tape[1280]["AV"]
    count = original["operations"]
    select = count["attention_scores.placement"] + count["attention_scores.feedback"]
    baseline = canonical + base_whole.pim + base_whole.mirror + select
    baseline += picker.prefix.gpu_values(hw, spec, B, live).upper_ticks
    candidate = canonical + new_whole.pim + new_whole.mirror + old_v.pim
    candidate += picker.tail_cost(hw, spec, B, live, live-C+1, "AV")
    old_delta = original["attention_and_canonical_ticks"]-baseline
    new_delta = mixed["attention_and_canonical_ticks"]-candidate
    return dict(ema_expected_attention_ticks=baseline, hybrid_expected_attention_ticks=candidate,
                ema_attention_delta_ticks=old_delta, hybrid_attention_delta_ticks=new_delta)


def main():
    hw_receipts = [HERE / name / "result.json" for name in
                   ("fast-host-small", "fast-host-large", "fast-host-b8-cross")]
    assert all(load(path)["status"] == "passed" for path in hw_receipts)
    binary = HERE / "fast-host-build/libpaise_study.so"
    full, hw, picker, old, new, tape, predictor, incentives = calibration()
    spec = replace(full, layers=1)
    atu = load(WORK["FROZEN"].full.BASELINE)["atu_parameters"]
    OUT.mkdir()
    records = []
    for seed in SEEDS:
        arrays = input_tensors(spec, seed)
        for context in CONTEXTS:
            print("START_ENDPOINT", seed, context, flush=True)
            original = endpoint(spec, hw, binary, context, arrays, old, True, atu, predictor, incentives)
            mixed = endpoint(spec, hw, binary, context, arrays, new, False, atu, predictor, incentives)
            row = dict(seed=seed, context=context, original=original, mixed=mixed,
                       comparison=reconcile(context, hw, full, picker, tape, original, mixed))
            save(OUT / f"seed-{seed}-context-{context}.json", row)
            records.append(row)
            print("NATIVE_PAIRED_ENDPOINT", seed, context, row["comparison"], flush=True)
    # Charge endpoint residuals against the paired R200 report. Position-wise coverage is sampled.
    report = load(HERE / "request-boundary/request-boundary.json")
    row, = [x for x in report["request_replay_rows"]
            if (x["model"],x["batch"],x["context"],x["steps"]) == ("llama2_7b",B,C,R)]
    costs = row["decode_costs_ticks"]
    old_delta = min(0, *(x["comparison"]["ema_attention_delta_ticks"] for x in records))
    new_delta = max(0, *(x["comparison"]["hybrid_attention_delta_ticks"] for x in records))
    first = [x for x in records if x["context"] == C]
    ema_setup = min(0, *(sum(x["original"]["setup_ticks"].values())-tape[2048]["AS"].setup for x in first))
    new_setup = max(0, *(sum(x["mixed"]["setup_ticks"].values())-tape[1280]["AS"].setup-
                          tape[1280]["AV"].setup for x in first))
    ema = costs["ema"] + row["shared_prompt_ticks"] + 32 * (R*old_delta + ema_setup)
    trial = costs["candidate"] + row["shared_prompt_ticks"] + 32 * (R*new_delta + new_setup)
    save(OUT / "summary.json", dict(status="passed", scope="Native sampled endpoint residuals plus shared GPU prefill and fixed-length graph replay",
                                     endpoint_samples=len(records), raw_native_queries=sum(x["original"]["queries"]+
                                     x["mixed"]["queries"] for x in records),
                                     phases=["DLA","ATU","sync","transfer","PIM","GPU attention","canonical KV"],
                                     projected_request_gain_after_sampled_residuals=1-trial/ema,
                                     pessimistic_original_ticks=ema, pessimistic_candidate_ticks=trial,
                                     old_attention_adjustment_ticks_per_layer_step=old_delta,
                                     mixed_attention_adjustment_ticks_per_layer_step=new_delta,
                                     cold_install_adjustment_ticks_per_layer={"ema":ema_setup,"mixed":new_setup},
                                     candidate_rows=new.used_rows()*32,
                                     hardware_sha256=digest(hw.path), backend_sha256=digest(binary),
                                     seed_set=list(SEEDS),
                                     limitation="Residual range covers the measured endpoints and seeds. The R200 full-graph ratio uses timing replay."))
    print("ENDPOINTS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

