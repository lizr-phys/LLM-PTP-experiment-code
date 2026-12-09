#!/usr/bin/env python3
"""Keep the original GPU gate intact; separately qualify exact PIM FP16 trajectories."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from compare_m1 import validate_pim_reference,CORE
from run_m1_batch import audit,inside
from compare_paise import clocks
from paise.motivation import read_json as read,dump_json as dump,sha,m1_measure
from paise.model import SPECS
from paise.hardware import Hardware
from paise.pretrained import GPT2_SHA256

def need(ok,msg):
    if not ok:raise ValueError(msg)
def error(a,b):
    x=a.astype(np.float32);y=b.astype(np.float32);d=x-y
    return dict(max_abs_error=float(np.max(abs(d))),relative_l2_error=float(np.linalg.norm(d.ravel())/max(1e-12,np.linalg.norm(y.ravel()))))

def qualify(case,cfg,batch):
    try:
        proof=audit(case,cfg,batch)
    except ValueError as exc:
        if str(exc)!="GPU/PIM tokens differs":raise
        original_error=str(exc)
    else:
        proof.update(usable_for_adaptation_plot=True,gpu_tokens_equal=True,
                     qualification="original_comparison_passed",original_gpu_comparison_passed=True)
        return proof
    roots={m:inside(case[m]) for m in ("gpu_only","paise")}
    rs={m:read(p/"result.json") for m,p in roots.items()}
    vs={m:read(p/"versions.json") for m,p in roots.items()}
    reference=validate_pim_reference(inside(case["reference"]),roots["paise"],cfg["output_length"])
    ref=rs["gpu_only"];steps=cfg["output_length"];n=cfg["input_length"]
    for mode,r in rs.items():
        need(read(roots[mode]/"execution.json")["completed"],"Incomplete execution")
        need(r["status"]=="executed" and r["mode"]==mode,"Wrong execution/mode")
        for key in ("model","seed","batch","input_length","output_length","hardware","precision",
                    "data_kind","weights_sha256","boundary","operator_count_checks"):
            need(r[key]==ref[key],"Pair control mismatch: "+key)
        for key,want in (("seed",cfg["seed"]),("batch",batch),("input_length",n),
                         ("output_length",steps),("pim_kv_capacity",cfg["pim_kv_capacity"])):
            need(r[key]==want,"Fixed configuration mismatch: "+key)
        need(r["model"]==SPECS[cfg["model"]].as_dict() and r["weights_sha256"]==GPT2_SHA256,"Model/weights differ")
        need(r["hardware"]==Hardware(inside(cfg["hardware"])).data,"Hardware differs")
        need(vs[mode]["gem5_sha256"]==vs["gpu_only"]["gem5_sha256"],"Binary mismatch")
        core={k:v for k,v in vs[mode]["inputs"].items() if k.startswith(CORE)}
        other={k:v for k,v in vs["gpu_only"]["inputs"].items() if k.startswith(CORE)}
        need(core==other and core,"Core code mismatch")
        for path,digest in core.items():need(sha(ROOT/path)==digest,"Core source changed")
        need(all(x["complete"] for x in r["operator_count_checks"]),"Incomplete graph")
        need([(x["token"],x["cache_length"]) for x in r["workload_checks"]]==
             [(x["token"],x["cache_length"]) for x in ref["workload_checks"]],"KV growth differs")
        t=r["timing"];need(t["end_tick"]-t["start_tick"]==t["simulated_ticks"]==t["exclusive_intervals_sum_ticks"],"Timeline mismatch")
        m1_measure(roots[mode])
    pim=rs["paise"]
    need(pim["offload_policy"]=="as_av","Not fixed AS+AV")
    need(all(row["attention_scores"]=="pim" and row["attention_values"]=="pim" and
             all(v=="gpu" for k,v in row.items() if not k.startswith("attention_"))
             for row in pim["plan"]["plan"].values()),"Placement changed")
    clock=clocks(roots["paise"]);need(clock["backend_cycles"]==clock["gem5_cycles"],"Clock mismatch")
    need(sum(x["calls"] for x in pim["timing"]["components"] if x["phase"]=="decode" and x["category"]=="pim_compute")==steps*SPECS[cfg["model"]].layers*2,"PIM kernel count differs")
    with np.load(roots["gpu_only"]/"numerical.npz",allow_pickle=False) as ga,np.load(roots["paise"]/"numerical.npz",allow_pickle=False) as pa:
        g={k:ga[k] for k in ga.files};p={k:pa[k] for k in pa.files}
    for k in ("prompt","tokens","logits","hidden","k","v"):
        need(g[k].shape==p[k].shape and np.isfinite(g[k]).all() and np.isfinite(p[k]).all(),"Nonfinite/shape mismatch")
    need(np.array_equal(g["prompt"],p["prompt"]),"Prompts differ")
    need(g["logits"].shape[:2]==(steps,batch),"Unexpected step/batch axes")
    for z in (g,p):need(np.array_equal(np.argmax(z["logits"],axis=-1),z["tokens"]),"Tokens not argmax of recorded logits")
    same=np.ones((steps,batch),dtype=bool);first=[];cache=[]
    def checked(a,b):
        q=error(a,b);need(q["relative_l2_error"]<=.02,"Same-history relative error exceeds original limit")
        q.update(tolerance_relative_l2=.02,tolerance_abs=.25,strict_gpu_absolute_passed=q["max_abs_error"]<=.25)
        return q
    for b in range(batch):
        mismatch=np.flatnonzero(g["tokens"][:,b]!=p["tokens"][:,b])
        length=n+steps-1
        if len(mismatch):
            t=int(mismatch[0]);same[t+1:,b]=False;length=n+t
            point=dict(batch_index=b,output_step_zero_based=t,gpu_token=int(g["tokens"][t,b]),pim_token=int(p["tokens"][t,b]))
            for label,z in (("gpu",g),("pim",p)):
                logits=z["logits"][t,b];top=np.argsort(logits)[-4:][::-1]
                point[label+"_top4"]=[dict(token=int(i),logit=float(logits[i])) for i in top]
                point[label+"_top_gap"]=float(logits[top[0]].astype(np.float32)-logits[top[1]].astype(np.float32))
            point["same_history_logits"]=checked(p["logits"][t,b],g["logits"][t,b])
            first.append(point)
        cache.append(dict(batch_index=b,common_prefix_length=length,
            **{k:checked(p[k][:,b,:,:length,:],g[k][:,b,:,:length,:]) for k in ("k","v")}))
    need(first,"Expected actual token divergence")
    prefix={k:checked(p[k][same],g[k][same]) for k in ("logits","hidden")}
    mismatches=[dict(step=int(t),batch_index=int(b),gpu_token=int(g["tokens"][t,b]),pim_token=int(p["tokens"][t,b]))
                for t,b in np.argwhere(g["tokens"]!=p["tokens"])]
    return dict(passed=False,original_gpu_comparison_passed=False,original_gpu_error=original_error,
        usable_for_adaptation_plot=True,gpu_tokens_equal=False,
        qualification="PIM_exact_FP16_trajectory; GPU_trajectory_diverges",
        numerical_policy="Exact independent PIM FP16 replay plus same-history original relative tolerance; original GPU token gate remains failed",
        pim_reference=reference,first_divergence=first,token_mismatches=mismatches,
        same_history_logits_hidden=prefix,same_history_kv_prefix=cache,
        post_divergence_global_gpu_error="Not accepted as same-input error: autoregressive inputs diverged",
        pairwise_same_output_claim=False,clock=clock,
        seconds={m:r["timing"]["simulated_seconds"] for m,r in rs.items()},
        paths={m:str(p) for m,p in roots.items()},
        artifacts_sha256={str(p/k):sha(p/k) for p in roots.values() for k in
            ("result.json","config.json","versions.json","execution.json","numerical.npz","operators.csv","tokens.csv")},
        reference_sha256=sha(inside(case["reference"])),MI100_measured=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gpu-only","paise","reference","condition-config","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--batch",type=int,required=True);a=p.parse_args()
    proof=qualify(dict(gpu_only=a.gpu_only,paise=a.paise,reference=a.reference),read(inside(a.condition_config)),a.batch)
    dump(inside(a.output),proof);print(proof["qualification"],"ORIGINAL_GPU_COMPARISON",proof["passed"])
if __name__=="__main__":main()
