"""Recover the logical GPT-2 decode state from checked native output receipts."""
import argparse
from pathlib import Path
from runpy import run_path
import json
import os
import sys
from time import monotonic

import numpy as np

HERE=Path(__file__).resolve().parent
KNOWN=HERE.parent/"scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(KNOWN))


def complete_rows(path):
    # An active writer appends each row then fsyncs. Ignore any line still being written.
    raw=path.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines(keepends=True) if line.endswith(b"\n")]
    if any(row["step"]!=i or row["verified_native_queries"]!=24 or row["decoded_tokens"]!=16
           for i,row in enumerate(rows)):
        raise ValueError("Incomplete or out-of-order native evidence")
    return rows


def save_suffix(out,cache,prefix,meta,digest):
    k=cache.k[...,prefix:cache.length,:].copy()
    v=cache.v[...,prefix:cache.length,:].copy()
    meta=dict(meta,length=cache.length,kv_suffix_sha256=digest(k,v))
    final=out/"canonical-suffix.npz"
    temp=out/"canonical-suffix.pending"
    with temp.open("xb") as stream:
        np.savez(stream,k=k,v=v,metadata=json.dumps(meta,sort_keys=True))
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(final)
    return final,meta


def restore_suffix(path,cache,expected,prefix,digest):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(archive["metadata"].item())
        k,v=archive["k"],archive["v"]
        if meta!=expected or digest(k,v)!=meta["kv_suffix_sha256"]:
            raise ValueError("Checkpoint has different inputs or invalid suffix contents")
        if not prefix<meta["length"]<=cache.capacity or cache.length!=prefix:
            raise ValueError("Invalid cache recovery boundary")
        span=cache.k[...,prefix:meta["length"],:]
        if k.shape!=span.shape or v.shape!=span.shape or k.dtype!=cache.k.dtype or v.dtype!=cache.v.dtype:
            raise ValueError("Restored K/V shape and store disagree")
        if digest(cache.k[...,:prefix,:],cache.v[...,:prefix,:])!=meta["prefix_cache_sha256"]:
            raise ValueError("Restore requires the same verified prefill")
        cache.k[...,prefix:meta["length"],:]=k
        cache.v[...,prefix:meta["length"],:]=v
        cache.length=meta["length"]


def main(native,out):
    began=monotonic()
    process_cfg=json.loads((native/"run-config.json").read_text())
    observations=complete_rows(native/"steps.jsonl")
    if not observations or len(observations)>=32:
        raise ValueError("Need at least one and fewer than 32 durable native steps")
    runner=run_path(str(HERE/"run-gpt-native.py"))
    replays=run_path(str(KNOWN/"replay-full-prefix.py"))
    digest=replays["frozen"].full.digest
    sha=runner["digest_file"]
    spec=runner["SPECS"]["gpt2_small"]
    prior=KNOWN/"native-gpt-holdout"
    receipt_path=prior/"b16-c480-k512/native.csv"
    original_path=KNOWN/"gpt-b16-full"/"paper-ema"/"result.json"
    plan=KNOWN/"gpt-b16-prepared-plan.json"
    checks={"plan_sha256":plan,"capacity_prior_sha256":receipt_path,"reference_sha256":original_path,
            "library_sha256":runner["prefix"].full.LIBRARY,"hardware_sha256":runner["HARDWARE"],
            "executable_sha256":HERE/"run-gpt-native.py"}
    if any(sha(path)!=process_cfg[name] for name,path in checks.items()):
        raise ValueError("The active run is associated with a different experiment or library")
    old=json.loads((KNOWN/"gpt-b16-full"/"inputs.json").read_text())
    if old!=process_cfg["inputs"]:
        raise ValueError("Native run inputs differ from the validated old reference")
    replayed=[]
    with (KNOWN/"gpt-full-prefix-once"/"checkpoint.jsonl").open() as stream:
        replayed=[json.loads(line) for line in stream]
    if len(replayed)!=32:
        raise ValueError("The existing complete numerical reference must have 32 steps")

    config=json.loads(runner["prefix"].full.BASELINE.read_text())
    weights=runner["GPT2Weights"](runner["ROOT"]/config["weights_dir"])
    rng=np.random.default_rng(old["seed"])
    batch,context,steps=16,480,32
    prompt=rng.integers(100,5000,size=(batch,context-1),dtype=np.int32)
    tokens=rng.integers(100,5000,size=(batch,steps),dtype=np.int32)
    if (weights.sha256,digest(prompt),digest(tokens))!=tuple(
            old[key] for key in ("weights_sha256","prompt_sha256","decode_input_sha256")):
        raise ValueError("Different checkpoint or tokens in recovery")
    out.mkdir()
    print("VERIFY_NATIVE_BEFORE_RESTORE",len(observations),flush=True)
    model,cache=runner["helper"].prepare(spec,weights,prompt)
    prefix=context-1
    if cache.length!=prefix or digest(cache.k[...,:prefix,:],cache.v[...,:prefix,:])!=old["prefix_cache_sha256"]:
        raise ValueError("The reconstructed prefill does not match native prefill")
    hw=runner["Hardware"](runner["HARDWARE"])
    backend=replays["ModelBackend"](hw,runner["ROOT"])
    stats=runner["Statistics"](backend)
    names=runner["NAMES"]
    tape=replays["prepare_receipt"](receipt_path)
    native_profiles=runner["read_profiles"](prior)[spec.name,batch,context][512]
    allocation=runner["Allocation"](tuple(native_profiles[op] for op in names),(spec.layers,spec.layers))
    exe=replays["ReplayedPrefix"](spec,hw,backend,stats,"paise",batch,prefix,"as_av",cache.capacity,
                                   frontend="atu_forward",output_path="active",atu_parameters=config["atu_parameters"],
                                   prefix_tokens=prefix,read_only=names.values(),receipt=tape)
    model.exec=exe
    exe.load_plan(allocation,cache,context)
    routes=runner["prepare"](exe,context,steps,receipt_path,plan)
    if any(route is not routes[0] for route in routes):
        raise ValueError("Recovery version expects the qualified constant route")
    exe.plan=routes[0]
    # Include rows fsynced while rebuilding the prefix, unless the original run just ended.
    fresh=complete_rows(native/"steps.jsonl")
    if fresh[:len(observations)]!=observations:
        raise ValueError("A supposedly durable native row changed")
    observations=fresh[:31]
    verified=[]
    for j,row in enumerate(observations):
        count=exe.replayed_queries
        logits,_,_=runner["helper"].advance(model,exe,cache,tokens,j,install_routes=False)
        if (digest(logits)!=row["output_hash"] or digest(logits)!=replayed[j]["logits_sha256"] or
                np.argmax(logits,axis=-1)[:,0].tolist()!=row["argmax"] or
                exe.replayed_queries-count!=row["verified_native_queries"]):
            raise ValueError(f"Direct native result and reconstruction differ at step {j}")
        verified.append(dict(step=j,pim_arithmetic_checks=row["verified_native_queries"],
                             exact_logit_sha256=row["output_hash"]))
        print("NATIVE_HASH_MATCH",j+1,"/",len(observations),flush=True)

    serial=json.dumps(observations,separators=(",",":"),sort_keys=True).encode()
    import hashlib
    suffix,meta=save_suffix(out,cache,prefix,
                            dict(native_rows_sha256=hashlib.sha256(serial).hexdigest(),
                                 hardware_sha256=process_cfg["hardware_sha256"],
                                 plan_sha256=process_cfg["plan_sha256"],weights_sha256=weights.sha256,
                                 decode_input_sha256=old["decode_input_sha256"],
                                 prefix_cache_sha256=old["prefix_cache_sha256"]),
                            digest)
    # Fault injection affects only this local replica, never the live native process.
    cache.k[...,prefix:cache.length,:].fill(0)
    cache.v[...,prefix:cache.length,:].fill(0)
    cache.length=prefix
    restore_suffix(suffix,cache,meta,prefix,digest)
    n=len(observations)
    nxt,_,_=runner["helper"].advance(model,exe,cache,tokens,n,install_routes=False)
    if digest(nxt)!=replayed[n]["logits_sha256"]:
        raise ValueError("Restored suffix changed the next decoded token's logits")
    report=dict(status="passed",model="gpt2_small",batch=batch,initial_context=context,
                restored_native_steps=n,native_query_outputs_backed=24*n,paired_decoded_positions=n*batch,
                checked_next_step_against_other_full_replay=n+1,native_clock_restored=False,
                native_scope="Full-layer bitwise arithmetic checked against durable native rows",
                resume_scope="Numerical cache recovered; a separate native segment must retain its own timing provenance",
                checkpoint_bytes=suffix.stat().st_size,checkpoint_sha256=sha(suffix),metadata=meta,
                rows=verified,host_elapsed_seconds=monotonic()-began)
    (out/"recovery-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--native",type=Path,required=True)
    args.add_argument("--out",type=Path,required=True)
    cfg=args.parse_args()
    main(cfg.native,cfg.out)

