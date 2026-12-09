"""Reprice the 8-observation freeze and PAISE against the witnessed R200 ledger."""
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
TRACE = HERE / "llama-r200-sampled-grid" / "result.json"
OUTPUT = TRACE.with_name("baselines.json")
LONG = run_path(str(HERE / "run-llama-long-graph.py"))


def main():
    trace = LONG["load"](TRACE)
    spec, hw, (old_plan, _, predictor, incentives), _, sources = LONG["context_prior"]()
    if trace["status"] != "passed" or any(trace["source_sha256"].get(k) != v for k, v in sources.items()):
        raise ValueError("The controlled comparison must use the same native envelope")
    old = trace["policies"]["manuscript-ema"]
    new = trace["policies"]["hybrid"]["whole_request_ticks"] + trace["gate_lookup_ticks"]
    layers, steps = trace["layers"], trace["steps"]
    driver = LONG["driver"]
    reference_hw = driver["Hardware"](LONG["HARDWARE"])
    reference_hw.dla_model = None
    batch, context = trace["batch"], trace["initial_context"]
    profiles = driver["read_profiles"](driver["PROFILE"] / "native-llama")[(spec.name, batch, context)]
    capacity = old_plan.profiles[0].capacity
    full_paise, scores = driver["paise_reference"](profiles[capacity], reference_hw, spec, batch, context, capacity)
    if (full_paise.counts != (layers, 0) or old_plan.counts != (1, 0)
            or layers != spec.layers or steps < 8 or scores != incentives or scores[1] >= 0):
        raise ValueError("This control requires source-anchored PAISE to place only AS on PIM")

    # Each AS observation is a subset of one layer's nonnegative decode ledger.
    # Convex EMA updates and the warm-start average stay within the worst ratio.
    prior = predictor[LONG["NAMES"]["AS"]]
    forecast = prior["pim_ticks"] + prior["runtime_ticks"]
    all_steps_one_layer = sum(old["decode_phases_ticks"].values()) / layers
    worst_score = incentives[0] - max(0, all_steps_one_layer - forecast)
    if worst_score <= 0:
        raise ValueError("A warm-start route change requires an explicit replay")

    decision = hw.cost(32, 8, 8, 1, descriptor=False).upper_ticks
    feedback = hw.cost(80, 24, 20, 1, descriptor=False).upper_ticks
    if (decision + feedback) * layers * steps != old["decode_phases_ticks"]["scheduler"]:
        raise ValueError("Scheduler receipt does not cover this all-PIM AS path")
    paise = trace["reconstructed_paise_ticks"]
    ema = old["whole_request_ticks"]
    eight = paise + layers * (steps * decision + 8 * feedback)
    if not paise < eight < ema:
        raise ValueError("Expected feedback overhead to vanish after the eighth observation")
    times = dict(reconstructed_paise=paise, manuscript_ema=ema, eight_stop=eight, candidate=new)
    result = dict(status="passed", scope="Common sampled R200 timing envelope; conservative warm-start proof",
                  eight_stop="Warm-start on eight observations and charge per-call placement, stop later feedback events",
                  shared_as_placement_steps=steps, shared_av_placement_steps=steps,
                  score_lower_bound_ticks=worst_score, scheduler_decision_ticks=decision,
                  scheduler_feedback_ticks=feedback, request_ticks=times,
                  normalized_to_reconstructed_paise={k: v / paise for k, v in times.items()},
                  candidate_reduction_vs_eight_stop=1-new/eight,
                  saved_early_stop_vs_ema_ns=(ema-eight)*1e9/hw.tick_hz,
                  witness_ledger_sha256=LONG["FP"](TRACE))
    with OUTPUT.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
