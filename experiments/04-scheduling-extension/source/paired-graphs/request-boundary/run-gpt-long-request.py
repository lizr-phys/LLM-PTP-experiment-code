"""Complete two token-level long-request pairs with native endpoint prices."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from paise.experiment import PaiseExecutor
from paise.model import KVCache, Transformer, check_decode_workload
from paise.statistics import Statistics

HERE = Path(__file__).resolve().parent
STEPS, BATCH, CONTEXT = 64, 16, 512
PROBE_SEEDS = (93411, 93439)
BASE = run_path(str(HERE / "run-gpt-c512-greedy.py"))
BOUNDARY = run_path(str(HERE / "audit-request-boundary.py"))
# The prior qualified packed layer checks the first and last token.
BASE["NumericPrefix"]._pim_attention.__globals__["R"] = STEPS


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def input_case(index, directory, checkpoint):
    source = HERE / "gpt-text"
    meta = read(source / "inputs.json")
    existing = source / "fixed-inputs.npy"
    if index == 0:
        assert digest(existing) == meta["token_file_sha256"]
        return np.load(existing, allow_pickle=False), meta
    text = run_path(str(HERE / "prepare-gpt-text.py"))
    encoder = text["Encoder"](checkpoint)
    assert encoder.encode("Hello, world!") == [15496, 11, 995, 0]
    seed = 93467
    rng = np.random.default_rng(seed)
    samples, provenance = [], []
    for record in meta["book_sources"]:
        path = source / f'pg{record["book"]}.txt'
        assert digest(path) == record["sha256"]
        clean = text["normalized_text"](path)
        tokens = encoder.encode(clean)
        assert len(tokens) == record["encoded_tokens"] and encoder.decode(tokens) == clean
        width = len(tokens) // 6
        intervals = []
        for region, (old_first, old_last) in enumerate(record["windows"], start=1):
            candidates = np.arange(region * width, (region + 1) * width - CONTEXT + 1)
            valid = candidates[(candidates + CONTEXT <= old_first) | (candidates >= old_last)]
            first = int(rng.choice(valid))
            intervals.append([first, first + CONTEXT])
            samples.append(tokens[first:first + CONTEXT])
        provenance.append(record | {"windows": intervals})
    data = np.array(samples, dtype=np.int32)
    assert data.shape == (BATCH, CONTEXT)
    assert len({x.tobytes() for x in np.concatenate((data, np.load(existing, allow_pickle=False)))}) == 2 * BATCH
    saved = directory / "prompts.npy"
    with saved.open("xb") as f:
        np.save(f, data)
    return data, dict(seed=seed, token_file_sha256=digest(saved), book_sources=provenance,
                      scheme=meta["scheme"], source_prompts_sha256=digest(existing))


def measure_probes(root):
    paths = [root / f"native-{seed}.json" for seed in PROBE_SEEDS]
    profiles = [read(p) for p in paths]
    costs, setup = [], []
    expected = {1, 32, STEPS}
    for p, seed in zip(profiles, PROBE_SEEDS, strict=True):
        assert p["status"] == "passed" and p["seed"] == seed and p["model"] == "gpt2_small"
        assert (p["batch"], p["initial_context"], p["capacity"], p["pim_checks"]) == (16, 512, 512, 6)
        assert p["tick_hz"] == 1_200_000_000_000 and {r["tail"] for r in p["rows"]} == expected
        setup.append(p["initialization_ticks"])
        for r in p["rows"]:
            assert r["context"] == CONTEXT + r["tail"] - 1
            parts = r["split_parts"]
            assert sum(parts.values()) == r["serial_split_ticks"] and parts["pim_compute"] > 0
            costs.append(sum(v for k, v in parts.items() if k not in ("gpu_compute", "kv_update")))
    return max(setup), max(costs), [dict(path=p.name, sha256=digest(p)) for p in paths]


def prep(model, hw, cache, data):
    backend = BASE["helper"].ReconstructionBackend(hw, BASE["ROOT"])
    stats = Statistics(backend)
    exe = PaiseExecutor(
        model.spec, hw, backend, stats, "gpu_only", BATCH, CONTEXT - 1,
        "as_av", cache.capacity)
    model.exec = exe
    exe.set_phase("prefill")
    total = Counter()
    try:
        for start in range(0, CONTEXT - 1, 32):
            exe.calls.clear()
            stats.events.clear()
            before = backend.now()
            stop = min(start + 32, CONTEXT - 1)
            model.forward(data[:, start:stop], cache)
            total.update(BASE["core"]["check_timeline"](stats.events, before, backend.now()))
            model.last_attention.clear()
            print(f"Shared prefill {stop}/{CONTEXT - 1}", flush=True)
        assert sum(total.values()) == backend.now()
        expected = BOUNDARY["common_prompt"]("gpt2_small", BATCH, CONTEXT, "recorded_graph")
        assert backend.now() == expected["total_ticks"]
        return dict(total)
    finally:
        backend.close()


def decode(model, hw, cache, initial, placement, params, dual, log):
    backend = BASE["helper"].ReconstructionBackend(hw, BASE["ROOT"])
    stats = Statistics(backend)
    cls = BASE["NumericPrefix"] if dual else BASE["prefix"].full.CapacityExecutor
    opts = dict(prefix_tokens=CONTEXT - 1, read_only=BASE["NAMES"].values()) if dual else {}
    exe = cls(model.spec, hw, backend, stats, "paise", BATCH, CONTEXT - 1, "as_av", cache.capacity,
              frontend="atu_forward", output_path="active", atu_parameters=params,
              verify_pim=False, **opts)
    model.exec = exe
    try:
        exe.load_plan(placement, cache, CONTEXT)
        setup = BASE["core"]["check_timeline"](stats.events, 0, backend.now())
        stats.events.clear()
        rows, emitted, token = [], [], initial.copy()
        with log.open("x") as trace:
            for step in range(STEPS):
                assert cache.length == CONTEXT - 1 + step
                begin = backend.now()
                stats.events.clear()
                exe.calls.clear()
                exe.next_token(step, CONTEXT)
                if dual:
                    assert all(set(p.values()) == {"pim"} for p in exe.plan.values())
                scores = model.forward(token, cache)
                calls = [item | {"token": 0} for item in exe.calls]
                check_decode_workload(calls, model.spec, 1, CONTEXT + step, BATCH)
                assert np.isfinite(scores).all()
                chosen = scores.argmax(axis=-1).astype(np.int32)
                suppressed = int(np.count_nonzero(chosen == BASE["EOS"])) if step + 1 < STEPS else 0
                if suppressed:
                    scores[..., BASE["EOS"]] = -np.inf
                    chosen = scores.argmax(axis=-1).astype(np.int32)
                phases = BASE["core"]["check_timeline"](stats.events, begin, backend.now())
                row = dict(step=step + 1, context=CONTEXT + step, phases_ticks=dict(phases),
                           input=token[:, 0].tolist(), emitted=chosen[:, 0].tolist(), suppressed_eos=suppressed)
                trace.write(json.dumps(row) + "\n")
                trace.flush()
                model.last_attention.clear()
                emitted.append(chosen[:,0].copy())
                rows.append(row)
                token = chosen
                print(("Prefix" if dual else "EMA/GPU"), f"{step + 1}/{STEPS}", flush=True)
        checks = 0
        if dual:
            assert exe.split_counts == dict.fromkeys(BASE["NAMES"], model.spec.layers * STEPS)
            assert exe.exact_checks == 4
            checks = sum(exe.split_counts.values())
        real = sum(sum(r["phases_ticks"].values()) for r in rows)
        assert real + sum(setup.values()) == backend.now()
        return rows, np.stack(emitted, axis=1), dict(setup), checks
    finally:
        backend.close()


def run(index, root):
    calibration = read(HERE / "gpt-c512-heldout/summary.json")
    choice, = [r for r in calibration["coverage"] if r["output_steps"] == STEPS]
    assert calibration["status"] == "passed"
    assert tuple(choice[k] for k in ("with_budget_route", "as_mode", "av_mode", "as_layers", "av_layers", "as_capacity", "av_capacity")) == (
        "compiled", "prefix", "prefix", 12, 12, 512, 512)
    assert choice["manuscript_ticks"] == choice["paise_ticks"] == choice["eight_stop_ticks"] == choice["same_info_ema_ticks"]
    setup, native_each_layer, provenance = measure_probes(root)
    target = root / f"input-{index + 1}"
    target.mkdir()
    config = read(BASE["prefix"].full.BASELINE)
    checkpoint = BASE["ROOT"] / config["weights_dir"]
    data, origin = input_case(index, target, checkpoint)
    weights = BASE["GPT2Weights"](checkpoint)
    spec = BASE["SPECS"]["gpt2_small"]
    assert data.shape == (BATCH, CONTEXT) and len({row.tobytes() for row in data}) == BATCH
    model = Transformer(spec, weights=weights)
    kv = KVCache(spec, BATCH, CONTEXT + STEPS - 1)
    hw = BASE["Hardware"](BASE["HARDWARE"])
    prompt = prep(model, hw, kv, data)
    hash_kv = BASE["prefix"].full.digest
    init = hash_kv(kv.k[..., :CONTEXT-1,:], kv.v[..., :CONTEXT-1,:])
    tiers = BASE["read_profiles"](BASE["KNOWN"] / "native-gpt")[(spec.name, BATCH, CONTEXT)]
    layouts = tuple(tiers[512][op] for op in BASE["NAMES"])
    bare = BASE["Allocation"](layouts, (0, 0))
    frozen = BASE["Allocation"](layouts, (spec.layers, spec.layers))
    assert frozen.used_rows() <= hw.pim["data_rows"]
    write(target / "config.json", dict(prompts=origin, prompt_kv_sha256=init,
                                        model_checkpoint_sha256=weights.sha256, native_profiles=provenance,
                                        code_sha256=digest(Path(__file__)), hardware_sha256=digest(hw.path)))
    ema, a, empty, _ = decode(model, hw, kv, data[:, -1:], bare, config["atu_parameters"], False,
                               target / "ema-graph.jsonl")
    assert not empty
    kv.k[..., CONTEXT-1:,:] = 0
    kv.v[..., CONTEXT-1:,:] = 0
    kv.length = CONTEXT - 1
    assert hash_kv(kv.k[..., :CONTEXT-1,:], kv.v[..., :CONTEXT-1,:]) == init
    trial, b, replica, checks = decode(model, hw, kv, data[:, -1:], frozen, config["atu_parameters"], True,
                                      target / "candidate-graph.jsonl")
    assert hash_kv(kv.k[..., :CONTEXT-1,:], kv.v[..., :CONTEXT-1,:]) == init
    assert checks == spec.layers * 2 * STEPS and set(replica) <= {"dla", "atu_setup", "sync"} and sum(replica.values()) <= setup * spec.layers
    prompt_ticks = sum(prompt.values())
    baseline = sum(sum(r["phases_ticks"].values()) for r in ema)
    candidate_gpu = sum(sum(r["phases_ticks"].values()) for r in trial)
    prep_ticks = spec.layers * setup
    native_pim = STEPS * spec.layers * native_each_layer
    control_ticks = round(BOUNDARY["PRESSURE"] * hw.tick_hz / 1e9)
    candidate = candidate_gpu + prep_ticks + native_pim + control_ticks
    baseline_request = baseline + prompt_ticks
    candidate_request = candidate + prompt_ticks
    total = dict(status="passed", scope="Full pretrained GPU-model graph with a sampled native PIM timing envelope",
                 model=spec.name, layers=spec.layers, batch=BATCH, context=CONTEXT, steps=STEPS,
                 output_positions_per_arm=BATCH*STEPS, prompt_ticks=dict(prompt),
                 candidate_native_setup_ticks=prep_ticks, candidate_native_replay_ticks=native_pim,
                 candidate_control_tick_sensitivity=control_ticks,
                 original_decode_ticks=baseline, candidate_gpu_ticks=candidate_gpu,
                 candidate_decode_plus_admission_ticks=candidate,
                 original_request_ticks=baseline_request, candidate_request_ticks=candidate_request,
                 request_reduction=1-candidate_request/baseline_request,
                 candidate_normalized_to_paise=candidate_request/baseline_request,
                 gpt_fp16_packed_queries=checks, equal_positions=int(np.count_nonzero(a==b)),
                 equal_sequences=int(np.count_nonzero((a==b).all(axis=1))),
                 eos_suppression=dict(ema=sum(r["suppressed_eos"] for r in ema),
                                      prefix=sum(r["suppressed_eos"] for r in trial)))
    write(target / "comparison.json", total)
    print(json.dumps(total, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(0, 1), required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.case, args.root)

