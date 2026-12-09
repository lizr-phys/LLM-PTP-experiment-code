"""Prime the first full R200 layer using the production numerical checkpoint format."""
from argparse import Namespace
from collections import Counter
import json
from pathlib import Path
from runpy import run_path
from subprocess import run
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
LONG = run_path(str(HERE/"run-llama-long-graph.py"))
PRICE = run_path(str(HERE/"audit-llama-r200-sampled-grid.py"))
driver = LONG["driver"]
ARMS = LONG["ARMS"]
SEED = LONG["SEEDS"][0]
OUT = LONG["OUT"]
FINAL = OUT/f"seed-{SEED}"
SCRATCH = OUT/f"prime-seed-{SEED}"


def reject_old_state():
    if FINAL.exists() or SCRATCH.exists():
        raise ValueError("The R200 seed already has an execution directory")


def main():
    reject_old_state()
    spec, hw, plan, timing, sources = LONG["context_prior"]()
    args = Namespace(batch=LONG["BATCH"],context=LONG["CONTEXT"],steps=LONG["STEPS"],
                     chunk=64,seed=SEED,layers=LONG["DEPTH"])
    architecture = PRICE["load"](HERE/"llama-r200-sampled-grid/result.json")
    if any(architecture["source_sha256"].get(k)!=v for k,v in sources.items()):
        raise ValueError("The primary R200 timing ledger has a different source")
    tokens = np.random.default_rng(SEED).integers(
        spec.vocab,size=(args.batch,args.context+args.steps-1),dtype=np.int32)
    config = dict(sources=sources,shape=vars(args),weight_seed=LONG["WEIGHT_SEED"])
    model = driver["Transformer"](spec,seed=LONG["WEIGHT_SEED"],cache_bytes=480_000_000)
    spec_one = PRICE["replace"](spec,layers=1)
    SCRATCH.mkdir()
    prepared, old, common, initial = LONG["embed"](model,hw,args,tokens)
    states = [old,old.copy()]
    state = dict(config=config,layers=[],input_sha256=LONG["DIGEST"](tokens),
                 embedding_prompt=common,embedding_decode=initial)
    started = monotonic()
    conversions = LONG["LinearConversions"]()
    with conversions.install():
        cache, prompt, costs = LONG["prefill"](model,hw,spec_one,args,prepared,0)
        del prepared
        print(f"R200_PRIME_PREFILL seed={SEED} layers=1 wall={monotonic()-started:.2f}",flush=True)
        prefix = args.context-1
        fixed = LONG["prompt_kv_digest"](cache,prefix)
        record = dict(layer=1,prompt_phases=costs,shared_layer_kv_sha256=fixed)
        for i in (0,1) if SEED%2==0 else (1,0):
            cache.length = prefix
            arm = ARMS[i]
            states[i],record[arm] = LONG["decode"](model,spec_one,hw,args,cache,states[i],0,
                                                  arm,plan,timing[arm])
            if LONG["prompt_kv_digest"](cache,prefix)!=fixed:
                raise ValueError("The primed graph modified a shared frozen cache")
            print(f"R200_PRIME_ARM seed={SEED} arm={arm} steps={args.steps}",flush=True)
    del cache
    edges = PRICE["price_edges"](spec,hw)
    for arm,maths in zip(ARMS,(args.steps,2*args.steps),strict=True):
        row = record[arm]
        reference = architecture["policies"][arm]
        expected = Counter(reference["decode_phases_ticks"])
        expected.subtract({k:args.steps*v for k,v in edges.items()})
        if (row["packed_queries"]!=maths
                or any(expected[k]!=args.layers*row["device_phases"].get(k,0)
                       for k in expected.keys()|row["device_phases"].keys())
                or {k:args.layers*v for k,v in row["layout_phases"].items()}
                != reference["layout_phases_ticks"]):
            raise ValueError("The measured full-width numeric checkpoint does not price like the independent ledger")
    if architecture["shared_prefill_ticks"]!=sum(common.values())+args.layers*sum(costs.values()):
        raise ValueError("Primed full-width prefill graph differs from its independently audited price")
    record["activation_sha256"] = [LONG["DIGEST"](x) for x in (prompt,*states)]
    state["layers"].append(record)
    checkpoint = SCRATCH/"last-complete-layer.npz"
    driver["save_state"](checkpoint,prompt,*states,state)
    driver["atomic_json"](SCRATCH/"layer-01.json",record)
    receipt = dict(status="passed",scope="Full-width layer one of the R200 numerical graph with paired timing",
                   resumed_seed=SEED,packed_queries={arm:record[arm]["packed_queries"] for arm in ARMS},
                   prompt_context=prefix,decode_positions=args.steps,numeric_layers=1,full_depth=args.layers,
                   phase_price_sha256=LONG["FP"](HERE/"llama-r200-sampled-grid/result.json"),
                   checkpoint_sha256=LONG["FP"](checkpoint), wall_seconds=monotonic()-started)
    driver["atomic_json"](SCRATCH/"prime-receipt.json",receipt)
    run(["mv","--no-clobber","--no-target-directory",str(SCRATCH),str(FINAL)],check=True)
    if SCRATCH.exists() or not (FINAL/"prime-receipt.json").is_file():
        raise ValueError("The full graph started before the primed checkpoint could be published")
    print(json.dumps(receipt,indent=2),flush=True)


if __name__ == "__main__":
    main()
