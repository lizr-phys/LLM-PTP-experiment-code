"""Run the compiler-selected R2 GPU path on the exact matched Llama native smoke input."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import monotonic, thread_time_ns

import numpy as np

here=Path(__file__).resolve().parent
m=run_path(str(here/"run-llama-layered.py"))
from guarded_dispatch import dispatch, evaluate_menu


def main(out):
    start=monotonic()
    smoke=here/"llama-smoke"
    ref=json.loads((smoke/"comparison.json").read_text())
    if ref["status"]!="passed" or (here/"llama-smoke.exit").read_text().strip()!="0":
        raise ValueError("Expected the native matched cold-start receipt")
    args=argparse.Namespace(**{k:v for k,v in ref["config"].items() if k!="sha256"})
    if (args.batch,args.context,args.steps,args.layers)!=(8,1024,2,1):
        raise ValueError("The requested input does not match this short-horizon diagnostic")
    expected=json.loads((smoke/"layer-01.json").read_text())
    spec=m["SPECS"][m["MODEL"]]
    shape=(spec.name,args.batch,args.context)
    calibration=m["read_profiles"](m["PROFILE"]/"native-llama")[shape]
    hw=m["Hardware"](m["HARDWARE"])
    calibration_hw=m["Hardware"](m["HARDWARE"])
    calibration_hw.dla_model=None
    table={}
    for horizon in (2,32):
        route, _, _, _=evaluate_menu(m["PLANNER"],calibration_hw,shape,calibration,horizon)
        table[shape,horizon]=route
    route=dispatch(table,shape,args.steps)
    if (route.choice,route.as_mode,route.av_mode)!=("compiled","gpu","gpu"):
        raise ValueError(f"Cold-start policy did not avoid the installation: {route}")
    long=dispatch(table,shape,32)
    if (long.as_mode,long.av_mode,long.as_layers,long.av_layers)!=("prefix","prefix",32,32):
        raise ValueError("Policy protection unexpectedly removed the long workload placement")
    if dispatch(table,shape,None).choice!="manuscript-ema":
        raise ValueError("Missing fixed-length input failed to preserve the incumbent")
    control=[]
    for _ in range(4096):
        before=thread_time_ns()
        if dispatch(table,shape,args.steps) is not route:
            raise ValueError("Lookup mutated the approved route")
        control.append(thread_time_ns()-before)
    print("GUARD_PLAN",route,long,flush=True)

    model=m["Transformer"](spec,seed=args.weight_seed,cache_bytes=480_000_000)
    bound=args.context-1
    rng=np.random.default_rng(args.seed)
    tokens=rng.integers(spec.vocab,size=(args.batch,args.context+args.steps-1),dtype=np.int32)
    if m["FROZEN"].full.digest(tokens)!=ref["shared_input_sha256"]:
        raise ValueError("The fixed input differs from the native baseline")
    prefix=model.embed(tokens[:,:bound],0)
    recent,embed_ledger,_=m["gpu_edge_call"](model,hw,args,tokens[:,bound:],"embedding",start=bound)
    spec_one=replace(spec,layers=1)
    cache,_=m["prefill_layer"](model,spec_one,args,prefix,0)
    if m["FROZEN"].full.digest(cache.k,cache.v)!=expected["prefix_sha256"]:
        raise ValueError("Matched inputs did not produce the same canonical prefill tensors")
    print("MATCHED_PREFILL wall",round(monotonic()-start,2),flush=True)

    backend=m["StudyBackend"](hw,m["ROOT"])
    stats=m["Statistics"](backend)
    exe=m["PaiseExecutor"](spec_one,hw,backend,stats,"gpu_only",args.batch,bound,"none",cache.capacity)
    model.exec=exe
    decode_ledger=[]
    x=np.empty_like(recent)
    for step in range(args.steps):
        exe.set_phase("decode",step)
        stats.events.clear()
        exe.calls.clear()
        begin=backend.now()
        x[:,step:step+1]=model.forward_layer(recent[:,step:step+1],cache,0,bound+step,cache_layer=0)
        if tuple(row["name"] for row in exe.calls)!=m["LAYER_CALLS"]:
            raise ValueError("The guarded route did not execute the full decoder layer")
        decode_ledger.append(m["parts"](stats,begin))
    candidate,final_ledger,top=m["gpu_edge_call"](model,hw,args,x,"output")
    with np.load(smoke/"last-complete-layer.npz",allow_pickle=False) as data:
        state=json.loads(data["state"].item())
        if state["input_sha256"]!=ref["shared_input_sha256"] or len(state["layers"])!=1:
            raise ValueError("The native output state does not match the reference")
        baseline_logits,_,top_ref=m["gpu_edge_call"](model,hw,args,data["original"],"output")
    if not np.isfinite(candidate).all() or candidate.shape!=baseline_logits.shape:
        raise ValueError("Incomplete candidate logits")
    timing=Counter()
    for component in (*embed_ledger,*decode_ledger,*final_ledger):
        timing.update(component)
    if set(timing)!={"gpu_compute","kv_update"}:
        raise ValueError("An unselected native device incurred work")
    timing_ticks=sum(timing.values())
    old=ref["arms"]["manuscript-ema"]["total_ticks"]
    cpu_ns=int(median(control))
    rate=hw.tick_hz
    with_control=timing_ticks+round(cpu_ns*rate/1e9)
    answer=dict(status="passed",scope="Actual paired arithmetic, native PIM reference path, GPU architecture candidate and reference; one decoder layer diagnostic",
                model=spec.name,batch=args.batch,context=args.context,steps=args.steps,layers=1,
                input_sha256=ref["shared_input_sha256"],prefix_sha256=expected["prefix_sha256"],
                completed_tasks=args.batch*args.steps,
                argmax_same=int(np.count_nonzero(np.array(top)==np.array(top_ref))),
                max_logit_delta=float(np.max(np.abs(candidate.astype(np.float32)-baseline_logits))),
                baseline_device_ms=old*1e3/rate,guarded_device_ms=timing_ticks*1e3/rate,
                guarded_with_lookup_ms=with_control*1e3/rate,advantage_with_candidate_lookup=1-with_control/old,
                device_route=route.__dict__,long_menu_route=long.__dict__,candidate_native_pim_checks=0,
                baseline_native_pim_checks=ref["arms"]["manuscript-ema"]["native_checks"],
                lookup_cpu_median_ns=cpu_ns,ledger_ticks=dict(timing),
                host_wall_seconds=monotonic()-start)
    m["atomic_json"](out,answer)
    print(json.dumps(answer,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    main(args.output)

