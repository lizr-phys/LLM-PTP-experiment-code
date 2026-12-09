"""Add the common prompt cost to checked timing ledgers."""
import argparse
from collections import Counter
import csv
from functools import cache
from hashlib import file_digest
import json
from pathlib import Path

from paise.hardware import Hardware
from paise.model import SPECS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARDWARE = ROOT / "configs/hardware/gpu_trace_iccd_1000.json"
TRAINING = HERE / "guarded-menu-routine/all-cases.csv"
PRESSURE = 1_172_501
ONE_MILLISECOND = 1_200_000_000
ARCHIVES = (
    ROOT / "results/ablation-paired-20261117/gpu-trace/20261117T203210458314-gpt2_small-gpu_only-gpu_trace_iccd_1000",
    ROOT / "results/history/experiments/m1-llama-20261022-v2/A/b2/20261022T201437262891-llama2_7b-gpu_only-gpu_trace_512",
)


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def prompt_operators(hw, spec, batch, length, chunk, pretrained, logits):
    """Reconstruct the existing GPU executor's costs for the common prompt graph."""
    width, heads, head_dim, inner = spec.hidden, spec.heads, spec.head_dim, spec.intermediate
    llama = spec.architecture == "llama"
    norm = "rms_norm" if llama else "norm_attention"
    norm_bytes = (4 if pretrained else 2 if llama else 0) * width

    def op(name, outer, inner_width, read_bytes=None, write_bytes=None):
        return hw.elementwise(name, outer * inner_width, outer, inner_width, read_bytes, write_bytes)

    def event(name, layer, cost):
        return (name, layer, cost.read_bytes, cost.write_bytes, cost.upper_ticks)

    def embed(tokens):
        nbytes = 2 * batch * tokens * width
        return event("embedding", -1, op("embedding", batch * tokens, width, nbytes, nbytes))

    if llama and not logits:
        yield embed(length)
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        q = end - start
        tokens = batch * q
        hidden = tokens * width
        query_rows = tokens * heads
        scores = query_rows * end
        if not llama or logits:
            yield embed(q)
        for layer in range(spec.layers):
            qkv = hw.linear(3 * width, width, tokens, with_bias=pretrained)
            yield event("norm_attention", layer, op(norm, tokens, width, 2 * hidden + norm_bytes))
            yield event("qkv", layer, qkv)
            if llama:
                yield event("rope", layer, op("rope", query_rows, 2 * head_dim, 4 * hidden, 4 * hidden))
            canonical = hw.cost(4 * hidden, 4 * hidden, 2 * hidden, (2 * hidden + 255) // 256)
            yield event("kv.canonical", layer, canonical)
            as_gpu = hw.cost(2 * batch * heads * (end + q) * head_dim, 2 * scores,
                             3 * scores * head_dim, (scores + 3) // 4)
            yield event("attention_scores", layer, as_gpu)
            yield event("attention_scale", layer, op("attention_scale", query_rows, end))
            yield event("softmax", layer, op("softmax", query_rows, end))
            av_gpu = hw.cost(2 * (batch * heads * end * head_dim + scores), 2 * hidden,
                             3 * scores * head_dim, (hidden + 3) // 4)
            yield event("attention_values", layer, av_gpu)
            yield event("projection", layer, hw.linear(width, width, tokens, with_bias=pretrained))
            yield event("residual_attention", layer, op("residual_attention", tokens, width))
            yield event("norm_ffn", layer, op(norm, tokens, width, 2 * hidden + norm_bytes))
            yield event("ffn_up", layer, hw.linear(inner, width, tokens, with_bias=pretrained))
            if llama:
                yield event("ffn_gate", layer, hw.linear(inner, width, tokens))
                yield event("silu_gate", layer, op("silu_gate", tokens, inner))
            else:
                yield event("gelu", layer, op("gelu", tokens, inner))
            yield event("ffn_down", layer, hw.linear(width, inner, tokens, with_bias=pretrained))
            yield event("residual_ffn", layer, op("residual_ffn", tokens, width))
        if logits:
            yield event("norm_final", -1, op(norm, tokens, width, 2 * hidden + norm_bytes))
            yield event("lm_head", -1, hw.linear(spec.vocab, width, tokens))
            yield event("argmax", -1, op("argmax", tokens, spec.vocab))


def archived_checks():
    witnesses = []
    for directory in ARCHIVES:
        source = directory / "result.json"
        ops = directory / "operators.csv"
        run = read(source)
        assert run["status"] == "executed" and run["mode"] == "gpu_only"
        spec = SPECS[run["model"]["name"]]
        assert run["model"] == spec.as_dict()
        hardware = ROOT / "configs/hardware" / (run["hardware"]["name"] + ".json")
        hw = Hardware(hardware)
        assert run["hardware"] == hw.data and hw.tick_hz == 1_200_000_000_000
        length = run["input_length"] - 1
        generated = list(prompt_operators(hw, spec, run["batch"], length, length,
                                         run["data_kind"] == "pretrained_gpt2_fp16", True))
        recorded = [(r["name"], int(r["layer"]), int(r["read_bytes"]),
                     int(r["write_bytes"]), int(r["duration_ticks"]))
                    for r in table(ops) if r["phase"] == "prefill"]
        for expected, actual in zip(generated, recorded, strict=True):
            if expected != actual:
                raise ValueError(f"{spec.name} prefill row differs: {expected} vs {actual}")
        ticks = sum(r[-1] for r in generated)
        assert ticks == run["timing"]["start_tick"]
        witnesses.append(dict(model=spec.name, batch=run["batch"], prompt_positions=length,
                              operators_matched=len(recorded), ticks=ticks,
                              trace=str(ops.relative_to(ROOT)), source_sha256=sha(ops)))
    return witnesses


@cache
def common_prompt(model, batch, initial_context, implementation):
    hw = Hardware(HARDWARE)
    spec = SPECS[model]
    prompt = initial_context - 1
    pretrained = spec.architecture == "gpt2"
    if implementation == "recorded_graph":
        chunk = 32 if pretrained else 64
        logits = pretrained
    elif implementation == "single_prefill_without_prompt_logits":
        chunk = prompt
        logits = False
    else:
        raise ValueError(implementation)
    per_op = Counter()
    for name, _, _, _, ticks in prompt_operators(hw, spec, batch, prompt, chunk, pretrained, logits):
        per_op[name] += ticks
    return dict(prompt_positions=prompt, chunk=chunk, prompt_logits_included=logits,
                costs_ticks=dict(per_op), total_ticks=sum(per_op.values()))


def measurement(model, batch, context, steps, case_id, costs):
    assert costs["ema"] > 0 and costs["candidate"] > 0
    common = common_prompt(model, batch, context, "recorded_graph")
    alternate = common_prompt(model, batch, context, "single_prefill_without_prompt_logits")
    old, new = costs["ema"], costs["candidate"]
    return dict(source=case_id, model=model, batch=batch, context=context, steps=steps,
                effective_output_count=batch * steps, shared_prompt_ticks=common["total_ticks"],
                decode_costs_ticks=costs,
                decode_reduction=1 - new / old,
                request_reduction=1 - (new + common["total_ticks"]) / (old + common["total_ticks"]),
                single_prefill_reduction=1 - (new + alternate["total_ticks"]) / (old + alternate["total_ticks"]),
                max_shared_prompt_ms_for_5pct=(19 * old - 20 * new) / ONE_MILLISECOND,
                request_normalized_to_paise={p: (t + common["total_ticks"]) /
                                             (costs["paise"] + common["total_ticks"])
                                             for p, t in costs.items()} if "paise" in costs else None)


def observed_anchors():
    matching = read(HERE / "gpt-full-paired-verified.json")
    assert matching["status"] == "passed" and matching["compact_AS_both_clear_5pct"]
    assert len({a["input_sha256"] for a in matching["same_compact_AS_two_independent_inputs"]}) == 2
    assert tuple(matching["shape"][k] for k in ("batch", "context", "steps", "layers")) == (16, 480, 32, 12)
    rows = []
    for i, a in enumerate(matching["same_compact_AS_two_independent_inputs"], start=1):
        assert a["tokens_per_arm"] == 512 and a["native_checks"] == 384
        old = round(a.get("conservative_baseline_device_ms", a.get("original_total_ms", 0)) * ONE_MILLISECOND)
        new = round(a["candidate_total_with_control_ms"] * ONE_MILLISECOND)
        rows.append(measurement("gpt2_small", 16, 480, 32, f"native_compact_as_input_{i}",
                                dict(ema=old, candidate=new, paise=old)))
    for r in table(HERE / "native-fig7-and-payback.csv"):
        if r["output_steps"] != "32":
            continue
        model = r["model"]
        batch, context = int(r["batch"]), int(r["initial_context"])
        assert int(r["completed_tasks"]) == batch * 32
        old, new, paise = (int(r[k]) for k in ("ema_total_ticks", "candidate_total_ticks", "paise_reconstructed_ticks"))
        kind = "native_gpt_dual_prefix" if model == "gpt2_small" else "llama_native_trace_composition"
        rows.append(measurement(model, batch, context, 32, kind, dict(ema=old, candidate=new, paise=paise)))
        if model == "llama2_7b":
            rows.append(measurement(model, batch, context, 32, kind + "_candidate_charge",
                                    dict(ema=old, candidate=new + 1_200 * PRESSURE, paise=paise)))
    assert len(rows) == 5
    return rows


def sweep_anchors():
    guarded = table(TRAINING)
    heldout = read(HERE / "gpt-c512-heldout/summary.json")
    assert heldout["status"] == "passed"
    assert len({heldout[k] for k in ("training_seed", "holdout_seed", "frozen_validation_seed")}) == 3
    cold = {tuple(r[k] for k in ("model", "batch", "context", "steps")): r
            for r in table(HERE / "cold-admission-matrix.csv") if int(r["assumed_extra_pim_install_ns"]) == PRESSURE}
    results = []
    for r in guarded + heldout["coverage"]:
        batch, context, steps = map(int, (r["batch"], r["context"], r["output_steps"]))
        model = r["model"]
        assert int(r["completed_tasks"]) == batch * steps and int(r["layers"]) == SPECS[model].layers
        costs = {key: int(r[v]) for key, v in
                 {"paise":"paise_ticks", "ema":"manuscript_ticks", "early_stop":"eight_stop_ticks",
                  "same_info_ema":"same_info_ema_ticks", "oracle":"legal_oracle_ticks"}.items()}
        if context == 512 and model == "gpt2_small":
            costs["candidate"] = int(r["with_budget_observed_ticks"])
            kind = "independent_c512_calibration_replay"
            choice = r["with_budget_route"]
        else:
            found = cold[model, str(batch), str(context), str(steps)]
            assert int(found["baseline_ticks"]) == costs["ema"]
            costs["candidate"] = int(found["charged_before_choice_ticks"])
            kind = "independent_heldout_calibration_replay"
            choice = found["cold_choice"]
        assert costs["oracle"] <= min(costs.values())
        rec = measurement(model, batch, context, steps, kind, costs)
        rec["choice"] = choice
        results.append(rec)
    return results


def summarize(rows):
    groups = {}
    for r in rows:
        label = f'{r["model"]}/B{r["batch"]}/C{r["context"]}'
        groups.setdefault(label, []).append(r)
    def first(values, key):
        return min((r["steps"] for r in values if r[key] >= .05), default=None)
    return {shape: dict(first_swept_5pct_decode=first(values,"decode_reduction"),
                        first_swept_5pct_request=first(values,"request_reduction"),
                        first_swept_5pct_single_prefill=first(values,"single_prefill_reduction"),
                        worst_request_risk=1 - min(1 + r["request_reduction"] for r in values))
            for shape, values in sorted(groups.items())}


def write_result(destination, data):
    with destination.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    archived = archived_checks()
    observed, sweeps = observed_anchors(), sweep_anchors()
    labels = sorted({(r["model"], r["batch"], r["context"]) for r in observed + sweeps})
    prompt = {f"{model}/B{batch}/C{context}": {
        mode: common_prompt(model, batch, context, mode)
        for mode in ("recorded_graph", "single_prefill_without_prompt_logits")}
        for model, batch, context in labels}
    report = dict(
        status="passed", scope="Common GPU architectural prompt cost added once to each matched arm",
        clock_ticks_per_ms=ONE_MILLISECOND, candidate_stress_control_ns=PRESSURE,
        archived_row_checks=archived, observed_anchors=observed, common_prompt_costs=prompt,
        request_replay_summary=summarize(sweeps), request_replay_rows=sweeps,
        limitation="The added prompt cost uses the GPU architecture model. Larger sweep points use one-layer held-out timing; the extra candidate stress charge is a sensitivity input.",
        hardware_sha256=sha(HARDWARE))
    args.out.mkdir(parents=True)
    write_result(args.out / "request-boundary.json", report)
    with (args.out / "request-boundary.csv").open("x", newline="") as f:
        keys = ["source", "model", "batch", "context", "steps", "effective_output_count",
                "shared_prompt_ticks", "decode_reduction", "request_reduction",
                "single_prefill_reduction", "max_shared_prompt_ms_for_5pct", "choice"]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(observed + sweeps)
    print(json.dumps({
        "operator_witnesses": archived,
        "anchors": [{k:v for k,v in r.items() if k in ("source","model","request_reduction",
                  "shared_prompt_ticks","decode_reduction","max_shared_prompt_ms_for_5pct")}
                   for r in observed],
        "replay_summary": report["request_replay_summary"]}, indent=2))


if __name__ == "__main__":
    main()

