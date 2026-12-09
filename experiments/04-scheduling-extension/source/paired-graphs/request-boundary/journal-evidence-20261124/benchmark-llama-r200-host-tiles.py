"""Qualify cache-sized output tiles for exact Llama2 B8 one-step host GEMV."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic_ns, process_time_ns

import numpy as np

from paise.model import SPECS, Transformer, rms_norm


HERE=Path(__file__).resolve().parent
CASE=HERE/"llama-c1024-r200-graphs/seed-93611"
TILES=(64,128,256,512)
ROLES=("qkv","projection","ffn_up","ffn_gate","ffn_down")
SEED=73024


def linear_tiled(matmul, vector, weight, rows):
    n=weight.shape[0]
    result=np.empty((*vector.shape[:-1],n),dtype=np.float32)
    for start in range(0,n,rows):
        stop=min(start+rows,n)
        result[...,start:stop]=matmul(vector,weight[start:stop].T)
    return result


def timed(fn):
    a,b=process_time_ns(),monotonic_ns()
    y=fn()
    return y,(process_time_ns()-a,monotonic_ns()-b)


def active_shapes(spec):
    h,m=spec.hidden,spec.intermediate
    return dict(zip(ROLES,((3*h,h),(h,h),(m,h),(m,h),(h,m)),strict=True))


def samples():
    name=CASE/"last-complete-layer.npz"
    code=(CASE.parent/"seed-93611.exit").read_text().strip()
    comparison=json.loads((CASE/"comparison.json").read_text())
    if code!="0" or comparison["status"]!="passed" or comparison["layers"]!=32:
        raise ValueError("Required verified full-width activation witness")
    result=[]
    with np.load(name,allow_pickle=False) as state:
        for arm in ("original","candidate"):
            array=state[arm]
            if array.shape!=(8,200,4096) or array.dtype!=np.float16:
                raise ValueError("Unexpected activation witness dimensions")
            for i in (0,23,86,199):
                result.append(array[:,i:i+1,:].copy())
    return result,comparison["input_sha256"]


def pilot_role(model,name,dims,examples,repeats):
    out,hidden=dims
    weight=model.weight(model.spec.layers-1,name,out,hidden).astype(np.float32)
    if weight.shape!=(out,hidden) or not weight.flags.c_contiguous:
        raise ValueError("Unexpected prepared weight dimensions")
    vectors=[]
    for x in examples:
        normalized=rms_norm(x).astype(np.float32)
        if hidden!=x.shape[-1]:
            normalized=np.concatenate((normalized,normalized[...,::-1],
                                       normalized[...,:hidden-2*x.shape[-1]]),axis=-1)
        vectors.append(normalized)
    a=[]
    for vector in vectors:
        old=np.matmul(vector,weight.T)
        a.append((old.view(np.uint32).copy(),old.astype(np.float16).view(np.uint16).copy()))
    scores=[]
    for tile in TILES:
        mismatches=[0,0]
        time_old=[]
        time_new=[]
        for i in range(repeats):
            ref,half=a[i%len(vectors)]
            vector=vectors[i%len(vectors)]
            def original():
                return np.matmul(vector,weight.T)
            def tiled():
                return linear_tiled(np.matmul,vector,weight,tile)
            if i%2==0:
                ran_old,t0=timed(original)
                ran_new,t1=timed(tiled)
            else:
                ran_new,t1=timed(tiled)
                ran_old,t0=timed(original)
            mismatches[0]+=int(np.count_nonzero(ran_new.view(np.uint32)!=ref))
            mismatches[1]+=int(np.count_nonzero(ran_new.astype(np.float16).view(np.uint16)!=half))
            if np.any(ran_old.view(np.uint32)!=ref):
                raise ValueError("The reference was not bitwise stable across repeats")
            time_old.append(t0)
            time_new.append(t1)
        cpu_old=median(t[0] for t in time_old)
        cpu_new=median(t[0] for t in time_new)
        wall_old=median(t[1] for t in time_old)
        wall_new=median(t[1] for t in time_new)
        row=dict(tile_rows=tile,samples=repeats,fp32_mismatches=mismatches[0],fp16_mismatches=mismatches[1],
                 median_cpu_ms=[cpu_old/1e6,cpu_new/1e6],median_wall_ms=[wall_old/1e6,wall_new/1e6],
                 relative_cpu=cpu_new/cpu_old,relative_wall=wall_new/wall_old)
        scores.append(row)
        print(name,row,flush=True)
    return dict(operator=name,outputs=out,inputs=hidden,weight_bytes=weight.nbytes,tiles=scores)


def main(output,repeats):
    if os.environ.get("OPENBLAS_NUM_THREADS")!="2" or repeats<8:
        raise ValueError("Use the R200 graph's two BLAS threads and at least eight timing pairs")
    examples,source=samples()
    spec=SPECS["llama2_7b"]
    model=Transformer(spec,seed=SEED,cache_bytes=0)
    measurements=[pilot_role(model,name,dim,examples,repeats) for name,dim in active_shapes(spec).items()]
    best=[]
    for trial in measurements:
        options=[r for r in trial["tiles"] if r["fp32_mismatches"]==r["fp16_mismatches"]==0]
        if options:
            r=min(options,key=lambda v:v["relative_wall"])
            best.append(dict(operator=trial["operator"],tile_rows=r["tile_rows"],
                             relative_wall=r["relative_wall"],relative_cpu=r["relative_cpu"]))
    with Path(__file__).open("rb") as f:
        identity=file_digest(f,"sha256").hexdigest()
    report=dict(status="passed",scope="Host-only same-sum tiling pilot on the five full-width decode projection geometries",
                source_sha256=identity,source_input_sha256=source,weight_seed=SEED,threads=2,
                batch=8,positions_per_request=1,timing_scope="VM wall and process CPU time during a loaded pilot",
                measurements=measurements,fastest_bitwise_tiles_by_operation=best)
    output.parent.mkdir(exist_ok=True)
    with output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(best,indent=2),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--repeats",type=int,default=8)
    args=parser.parse_args()
    main(args.out,args.repeats)
