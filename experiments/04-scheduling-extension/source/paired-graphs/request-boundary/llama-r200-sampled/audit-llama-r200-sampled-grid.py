"""Audit the R200 ledger under the sampled native phase envelope.

Execute the original layer's shapes and timing hooks once per position. Use
broadcast zero weights and omit expensive multiplication. This prices a trace,
and never contributes numerical model outputs or new native device samples.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
LONG = run_path(str(HERE / "run-llama-long-graph.py"))
NATIVE = run_path(str(HERE / "run-llama-hybrid-endpoints.py"))
BOUNDARY = run_path(str(HERE / "audit-request-boundary.py"))
GATE = run_path(str(HERE / "output-horizon-gate.py"))
driver = LONG["driver"]
batch, initial, steps, depth = (LONG[k] for k in ("BATCH", "CONTEXT", "STEPS", "DEPTH"))
arms = LONG["ARMS"]
native_events = LONG["NATIVE_EVENTS"]
load = LONG["load"]
names = LONG["NAMES"]


class ShapeWeights:
    def __init__(self):
        self.generated_shapes = {}

    def validate_spec(self, spec):
        if spec.architecture != "llama":
            raise ValueError("Timing fixture expects Llama")

    def get(self, name, shape, scale=.02):
        return np.broadcast_to(np.float16(0), shape)


class ShapeLinear:
    def gpu_linear(self, name, layer, x, w, bias=None):
        rows = int(np.prod(x.shape[:-1]))
        self.stats.gpu(name, "gpu_compute", layer,
                       self.hw.linear(*w.shape, rows, with_bias=bias is not None))
        return np.zeros((*x.shape[:-1], w.shape[0]), dtype=np.float16)


class ShapeAttention(ShapeLinear):
    def _pim_attention(self, name, layer, cache, operand):
        self.note(name, layer, cache.shape)
        context = cache.shape[2]
        tag, width = ("as", context) if name == names["AS"] else ("av", self.spec.head_dim)
        operations = self.native_trace["steps"][self.token]["operations"]
        for part, category in (("align", "sync"), ("kernel", "pim_compute"),
                               ("pim_read", "transfer"), ("link_return", "transfer")):
            event = f"{tag}.{part}"
            if operations.get(event, 0):
                self.recorded_event(event, category, layer, operations[event])
        cost = self._output(name, context).cost(self.hw)
        self.stats.gpu(tag + ".reduce", "fused_reduce", layer, cost)
        return np.zeros((self.batch, self.spec.heads, 1, width), dtype=np.float16)


class Original(ShapeAttention, LONG["Original"]):
    pass


class Hybrid(ShapeAttention, LONG["Hybrid"]):
    pass


class Boundary(ShapeLinear, driver["PaiseExecutor"]):
    pass


def step_operations(events):
    out = Counter()
    for row in events:
        out[row["name"]] += row["duration_ticks"]
    return {k: v for k, v in out.items() if v}


def price_route(spec, hw, arm, plans, timing):
    old, new, predictor, incentives = plans
    backend = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](backend)
    one = replace(spec, layers=1)
    capacity = initial + steps - 1
    cache = driver["KVCache"](one, batch, capacity)
    cache.length = initial - 1
    cfg = dict(frontend="atu_forward", output_path="active", verify_pim=False,
               atu_parameters=load(LONG["FROZEN"].full.BASELINE)["atu_parameters"],
               native_trace=timing)
    args = (one, hw, backend, stats, "paise", batch, initial - 1, "as_av", capacity)
    model = driver["Transformer"](spec, weights=ShapeWeights())
    dummy = np.zeros((batch, 1, spec.hidden), np.float16)
    records = []
    try:
        if arm == arms[0]:
            exe = Original(*args, **cfg, feedback_rule="algorithm1_subtract",
                           feedback_smoothing=.8, feedback_window=8, native_profile=predictor)
            exe.static_scores = dict(zip(names.values(), incentives, strict=True))
        else:
            exe = Hybrid(*args, **cfg, prefix_tokens=initial - 1, read_only=(names["AV"],))
        model.exec = exe
        exe.load_plan(old if arm == arms[0] else new, cache, initial)
        for category, duration in timing["setup"].items():
            if duration:
                exe.recorded_event("native.initial." + category, category, -1, duration)
        setup = driver["parts"](stats, 0)

        for step in range(steps):
            stats.events.clear()
            exe.calls.clear()
            begin = backend.now()
            exe.next_token(step, initial)
            model.forward_layer(dummy, cache, 0, initial + step - 1)
            expected = driver["LAYER_CALLS"]
            context = tuple(op["shape"][2] for op in exe.calls if op["name"] in names.values())
            if tuple(row["name"] for row in exe.calls) != expected or context != (initial + step,)*2:
                raise ValueError("Price fixture skipped part of the full-width layer graph")
            costs = driver["parts"](stats, begin)
            ops = step_operations(stats.events)
            if (sum(ops.values()) != sum(costs.values()) or not ops.get("as.kernel")
                    or bool(ops.get("av.kernel")) != (arm == arms[1])
                    or not ops.get("kv.k.write") or any(k.startswith("kv.v.") for k in ops)):
                raise ValueError(f"Unexpected placement or KV cost at position {step} {arm}")
            records.append(dict(phases=costs, operations=ops))
        feedback = exe.feedback_rows
        if arm == arms[0] and (len(feedback) != steps or any(
                row["resource"] != "pim" or row["corrected_incentive_ticks"] <= 0
                for row in feedback)):
            raise ValueError("The sampled native phase envelope changed original EMA placement")
        return setup, records, feedback
    finally:
        backend.close()


def price_edges(spec, hw):
    backend = driver["StudyBackend"](hw, driver["ROOT"])
    stats = driver["Statistics"](backend)
    exe = Boundary(spec, hw, backend, stats, "gpu_only", batch, initial, "none",
                   initial + steps - 1)
    model = driver["Transformer"](spec, weights=ShapeWeights(), executor=exe)
    try:
        exe.set_phase("decode", 0)
        hidden = model.embed(np.zeros((batch, 1), np.int32), initial - 1)
        model.finish(hidden)
        if tuple(row["name"] for row in exe.calls) != ("embedding", "norm_final", "lm_head", "argmax"):
            raise ValueError("Incomplete model boundaries")
        return driver["parts"](stats, 0)
    finally:
        backend.close()


def bind_endpoints(rows, ledger):
    prefixes = ("kv.", "as.", "av.", "attention_scores.")
    for row in rows:
        index = row["context"] - initial
        for arm, key in zip(arms, ("original", "mixed"), strict=True):
            phase, trace, _ = ledger[arm]
            measured = row[key]["operations"]
            actual = trace[index]["operations"]
            attention = {k: v for k, v in actual.items()
                         if k.startswith(prefixes) or k in names.values()}
            for k in native_events:
                attention.pop(k, None)
                if measured.get(k):
                    attention[k] = measured[k]
            if attention != {k: v for k, v in measured.items() if v}:
                diff = {k: (attention.get(k), measured.get(k))
                        for k in attention.keys() | measured.keys()
                        if attention.get(k) != measured.get(k)}
                raise ValueError(f"Endpoint price mismatch {row['seed']} C{row['context']} {key}: {diff}")
            if index == 0 and any(phase.get(k, 0) != row[key]["setup_ticks"].get(k, 0)
                                  for k in ("atu_setup", "dla")):
                raise ValueError(f"Cold DLA or ATU prices differ for {key}")


def aggregate(spec, hw, ledger, edges):
    request = load(HERE / "request-boundary/request-boundary.json")
    common = BOUNDARY["common_prompt"](spec.name, batch, initial, "recorded_graph")
    prompt = common["total_ticks"]
    pressure = round(request["candidate_stress_control_ns"] * hw.tick_hz / 1e9)
    lookup = round(GATE["measure"]() * hw.tick_hz / 1e9)
    summaries = {}
    tracks = {}
    for arm, (setup, records, feedback) in ledger.items():
        start = depth*sum(setup.values())+(pressure if arm == arms[1] else 0)
        amounts = [start]
        phases = Counter()
        for row in records:
            current = Counter({k: depth*v for k, v in row["phases"].items()})
            current.update(edges)
            phases.update(current)
            amounts.append(amounts[-1] + sum(current.values()))
        total = prompt + amounts[-1]
        tracks[arm] = tuple(amounts)
        summaries[arm] = dict(decode_phases_ticks=dict(phases),
                              layout_phases_ticks={k: depth*v for k, v in setup.items()},
                              whole_request_ticks=total,
                              extra_control_ticks=(pressure if arm == arms[1] else 0),
                              smallest_ema_score=min((r["corrected_incentive_ticks"]
                                                      for r in feedback), default=None))
    old, new = (summaries[k]["whole_request_ticks"] for k in arms)
    paise = old - summaries[arms[0]]["decode_phases_ticks"]["scheduler"]
    curve = GATE["Curve"]("Llama2 B8/C1024/R200",tracks[arms[0]],tracks[arms[1]],prompt,
                         "Shape-complete timing trace with six native endpoint receipts")
    hot, cold = (GATE["summarize"](curve, shared, lookup) for shared in (0, prompt))
    prior, = [r for r in request["request_replay_rows"]
              if (r["model"], r["batch"], r["context"], r["steps"]) == (spec.name, batch, initial, steps)]
    return dict(policies=summaries, shared_prefill_ticks=prompt, gate_lookup_ticks=lookup,
                reconstructed_paise_ticks=paise,
                native_envelope_fig7_normalized={arms[0]:old/paise, arms[1]:(new+lookup)/paise},
                gain_vs_manuscript_ema=1-(new+lookup)/old,
                gain_vs_reconstructed_paise=1-(new+lookup)/paise,
                additional_ticks_allowable_at_five_percent=(19*old-20*(new+lookup))//20,
                additional_ticks_allowable_at_break_even=old-new-lookup,
                prior_holdout_replay_fig7_normalized=prior["request_normalized_to_paise"],
                prior_holdout_replay_legal_oracle_speedup_vs_paise=1/prior["request_normalized_to_paise"]["oracle"],
                early_stop_curve=dict(decode=hot, whole_request=cold))


def main(out):
    if (HERE / "llama-c1024-r200-endpoints.exit").read_text().strip() != "0":
        raise ValueError("Native endpoint lane did not complete")
    spec, hw, plans, timing, identity = LONG["context_prior"]()
    rows, _ = LONG["receipts"](LONG["ENDPOINTS"], NATIVE["CONTEXTS"], NATIVE["SEEDS"])
    # Keep the structural pass's progress lines out of the quantitative receipt.
    with redirect_stdout(StringIO()):
        ledger = {arm: price_route(spec, hw, arm, plans, timing[arm]) for arm in arms}
    bind_endpoints(rows, ledger)
    result = dict(status="passed", scope="Timing audit, no numerical model outputs",
                  evidence="Shape-complete route pricing cross-checked against six native attention probes",
                  model=spec.name, batch=batch, initial_context=initial, steps=steps, layers=depth,
                  baseline_as_layout_capacity=plans[0].profiles[0].capacity,
                  candidate_layout_capacities=[p.capacity for p in plans[1].profiles],
                  algorithm1_initial_incentives=list(plans[3]), native_endpoint_rows=len(rows),
                  original_route_verified="AS PIM and AV GPU for all 200 positions",
                  tick_hz=hw.tick_hz, source_sha256=identity | {Path(__file__).name:driver["fingerprint"](Path(__file__))},
                  **aggregate(spec, hw, ledger, price_edges(spec, hw)))
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    compact = result.copy()
    del compact["source_sha256"]
    for mode, values in compact.pop("early_stop_curve").items():
        compact[mode] = {k: v for k, v in values.items() if k != "floor_choices"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
