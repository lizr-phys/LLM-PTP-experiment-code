"""Verify each completed R200 full numerical pair against its sealed price ledger."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
LONG = run_path(str(HERE/"run-llama-long-graph.py"))
ROOT = LONG["OUT"]
READ = LONG["load"]
FP, DIGEST = LONG["FP"], LONG["DIGEST"]
ARMS = LONG["ARMS"]
SEEDS = LONG["SEEDS"]


def normalize(phases):
    return {name:value for name,value in phases.items() if value}


def validate(seed, evidence):
    case = ROOT/f"seed-{seed}"
    result = READ(case/"comparison.json")
    spec, _, _, _, identity = LONG["context_prior"]()
    depth, batch, context, steps = (LONG[k] for k in ("DEPTH","BATCH","CONTEXT","STEPS"))
    shape = dict(batch=batch,context=context,steps=steps,chunk=64,seed=seed,layers=depth)
    config = dict(sources=identity,shape=shape,weight_seed=LONG["WEIGHT_SEED"])
    if evidence["native_endpoint_rows"] != 6 or any(evidence["source_sha256"].get(k) != v
                                                     for k,v in identity.items()):
        raise ValueError("The graph and reference used different native samples")
    p, a, b, state = LONG["driver"]["open_state"](case/"last-complete-layer.npz",config)
    tokens = np.random.default_rng(seed).integers(spec.vocab,size=(batch,context+steps-1),dtype=np.int32)
    if (state["input_sha256"] != DIGEST(tokens) or state["input_sha256"] != result["input_sha256"]
            or result["native_sample_sources"] != identity or len(state["layers"]) != depth):
        raise ValueError("The independent full-run input or layer count is invalid")
    for stream, length in ((p, context-1),(a, steps),(b, steps)):
        if stream.shape != (batch,length,spec.hidden) or stream.dtype != np.float16 or not np.isfinite(stream).all():
            raise ValueError("Checkpoint is missing a full-width numerical stream")
    if state["layers"][-1]["activation_sha256"] != [DIGEST(arr) for arr in (p,a,b)]:
        raise ValueError("Terminal activations did not come from the recorded layer")
    if (result["status"] != "passed" or result["output_positions_per_arm"] != batch*steps
            or result["added_online_probe_ticks"] != 0
            or not 0 <= result["argmax_matching"] <= batch*steps):
        raise ValueError("Invalid final workload")
    for i,row in enumerate(state["layers"],start=1):
        if row != READ(case/f"layer-{i:02d}.json") or row["layer"] != i:
            raise ValueError(f"Missing layer receipt {i}")
        for arm,queries in zip(ARMS,(steps,2*steps),strict=True):
            if row[arm]["packed_queries"] != queries:
                raise ValueError(f"Incomplete layer {i} numeric PIM calls")
    if sum(result["prefill_phases"].values()) != evidence["shared_prefill_ticks"]:
        raise ValueError("Prefill and candidate reference disagree")
    for arm in ARMS:
        observed = result["counters"][arm]
        expected = evidence["policies"][arm]
        for x,y in (("decode_phases","decode_phases_ticks"),("layout_phases","layout_phases_ticks")):
            if normalize(observed[x]) != normalize(expected[y]):
                raise ValueError(f"Failed {arm} accounting for {x}")
        if observed["request_ticks"] != expected["whole_request_ticks"]:
            raise ValueError("The full graph request differs from the prior phase price")
        if arm == ARMS[0] and observed["executed_packed_queries"] != depth*steps:
            raise ValueError("Missing original PIM arithmetic")
        if arm == ARMS[1] and observed["executed_packed_queries"] != 2*depth*steps:
            raise ValueError("Missing candidate PIM arithmetic")
    if result["reconstructed_paise_request_ticks"] != evidence["reconstructed_paise_ticks"]:
        raise ValueError("Reconstructed PAISE must use the same phase basis")
    old, new = (result["counters"][k]["request_ticks"] for k in ARMS)
    new += evidence["gate_lookup_ticks"]
    return dict(seed=seed, layers=depth, outputs_per_arm=batch*steps,
                matched_argmax=result["argmax_matching"], input_sha256=state["input_sha256"],
                result_sha256=FP(case/"comparison.json"), old_request_ticks=old,
                new_request_ticks_with_gate=new, reduction=1-new/old,
                reaches_target=100*new<=95*old)


def main(out):
    price = READ(HERE/"llama-r200-sampled-grid/result.json")
    cells = []
    for seed in SEEDS:
        receipt = ROOT/f"seed-{seed}.exit"
        log = ROOT/f"seed-{seed}.log"
        layers = sorted((ROOT/f"seed-{seed}").glob("layer-*.json"))
        if not receipt.is_file():
            phase = "running" if log.is_file() else "queued"
            cells.append(dict(seed=seed,status=phase,completed_layers=len(layers)))
            continue
        if receipt.read_text().strip() != "0":
            raise ValueError(f"Seed {seed} exited before validating")
        cells.append(dict(status="passed",**validate(seed,price)))
    complete = all(c["status"]=="passed" for c in cells)
    if complete and len({c["input_sha256"] for c in cells}) != len(SEEDS):
        raise ValueError("Full numerical pairs must use independent inputs")
    result = dict(status="passed" if complete else "pending",numeric_pairs=cells,
                  target_met=complete and all(c["reaches_target"] for c in cells),
                  scope="Full-shape fixed-input Llama2 numerical graph plus sampled native phase prices",
                  price_sha256=FP(HERE/"llama-r200-sampled-grid/result.json"))
    if out is not None:
        with out.open("x") as stream:
            json.dump(result,stream,indent=2)
            stream.write("\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    main(parser.parse_args().out)
