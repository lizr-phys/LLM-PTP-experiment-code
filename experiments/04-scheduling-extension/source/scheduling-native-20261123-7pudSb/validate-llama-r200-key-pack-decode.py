"""Confirm the integer K packing adapter in complete full-width decode steps."""
from argparse import ArgumentParser,Namespace
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
from runpy import run_path
from time import monotonic_ns,process_time_ns

import numpy as np


HERE=Path(__file__).resolve().parent
PILOT=run_path(str(HERE/"benchmark-llama-r200-key-pack.py"))
LONG=run_path(str(HERE/"run-llama-long-graph.py"))
DRIVER=LONG["driver"]
R=2
MODEL_SEED=LONG["WEIGHT_SEED"]
ACTIVATION_SEED=78829
LAYER=8


def fake_prompt(spec_one, args, inputs):
    cache=DRIVER["KVCache"](spec_one,args.batch,args.context+args.steps-1)
    length=args.context-1
    # Fill the canonical prompt identically without retaining a second full cache.
    for pos in range(0,length,32):
        stop=min(length,pos+32)
        for bank in (cache.k,cache.v):
            shape=bank[...,pos:stop,:].shape
            data=inputs.integers(-1024,1024,size=shape,dtype=np.int16)
            bank[...,pos:stop,:]=data.astype(np.float16)*np.float16(1/8192)
    cache.length=length
    return cache


def run_pair(arm, spec, hw, plan, native, args, fast):
    rng=np.random.default_rng(ACTIVATION_SEED)
    one=replace(spec,layers=1)
    cache=fake_prompt(one,args,rng)
    prompt_key=LONG["prompt_kv_digest"](cache,args.context-1)
    tokens=(rng.standard_normal((args.batch,args.steps,spec.hidden),dtype=np.float32)*.125).astype(np.float16)
    mdl=DRIVER["Transformer"](spec,seed=MODEL_SEED,cache_bytes=0)
    c0,w0=process_time_ns(),monotonic_ns()
    if fast:
        with PILOT["install"]():
            result,price=LONG["decode"](mdl,one,hw,args,cache,tokens,LAYER,arm,plan,native)
    else:
        result,price=LONG["decode"](mdl,one,hw,args,cache,tokens,LAYER,arm,plan,native)
    clocks=(process_time_ns()-c0,monotonic_ns()-w0)
    if LONG["prompt_kv_digest"](cache,args.context-1)!=prompt_key:
        raise ValueError("The candidate changed the canonical prefix")
    return (result,price,LONG["prompt_kv_digest"](cache,cache.capacity),prompt_key,clocks)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def main(out):
    spec,hw,plans,timing,sources=LONG["context_prior"]()
    args=Namespace(batch=LONG["BATCH"],context=LONG["CONTEXT"],steps=R)
    rows=[]
    for arm in LONG["ARMS"]:
        a,receipt,k,common,old_time=run_pair(arm,spec,hw,plans,timing[arm],args,False)
        b,trial,q,new_common,new_time=run_pair(arm,spec,hw,plans,timing[arm],args,True)
        if a.dtype!=np.float16 or a.tobytes()!=b.tobytes() or (receipt,k,common)!=(trial,q,new_common):
            raise ValueError(f"Numeric activations, K/V or ledger differed in {arm}")
        rows.append(dict(arm=arm,packed_arithmetic_ran=receipt["packed_queries"],decode_phases=receipt["device_phases"],
                         bitwise_output_and_canonical_kv=True,prompt_kv_sha256=common,
                         decode_output_sha256=LONG["DIGEST"](a),
                         host_old_cpu_wall_ms=[v/1e6 for v in old_time],
                         host_fast_pack_cpu_wall_ms=[v/1e6 for v in new_time]))
        print(rows[-1],flush=True)
    result=dict(status="passed",scope="Real full-width decoder layer for both routes, representative context and two numerical token steps",
                shape=dict(model=spec.name,batch=args.batch,context=args.context,steps_per_arm=R,parameter_layer=LAYER),
                activation_seed=ACTIVATION_SEED,model_seed=MODEL_SEED,samples=sources,cases=rows,
                adapter_sha256=digest(HERE/"benchmark-llama-r200-key-pack.py"),source_sha256=digest(Path(__file__)))
    out.parent.mkdir(exist_ok=True)
    DRIVER["atomic_json"](out,result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
