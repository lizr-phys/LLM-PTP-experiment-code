"""Actual PIM calls on one captured GPT2 attention block; no ATU or full LLM-PTP."""
import argparse,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from .backend import Gem5Backend
from .hardware import Hardware
from .model import SPECS,KVCache
from .statistics import Statistics
from .experiment import PaiseExecutor
from .layout import Layout,ColumnSequentialLayout

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,value): Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
def csv_write(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader();w.writerows(rows)

def main(argv):
    from replay_pim_fp16 import PIMArithmeticReference
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True);p.add_argument("--source",required=True)
    p.add_argument("--output",required=True);p.add_argument("--hardware",required=True)
    p.add_argument("--batch",type=int,required=True);p.add_argument("--context",type=int,required=True)
    p.add_argument("--samples",type=int,default=64);p.add_argument("--reference",type=int,default=8)
    p.add_argument("--warmup",type=int,default=4)
    a=p.parse_args(argv);root=Path(a.root).resolve();source=Path(a.source).resolve();out=Path(a.output).resolve()
    if not source.is_relative_to(root) or not out.is_relative_to(root):
        raise ValueError("Source and output must remain in the existing repository")
    out.mkdir(parents=True,exist_ok=True)
    wall=time.monotonic();sr=json.loads((source/"result.json").read_text())
    hw=Hardware(root/a.hardware);spec=SPECS["gpt2_small"];s=a.context;b=a.batch;layer=0
    if sr["model"]["name"]!=spec.name or sr["batch"]!=b or sr["hardware"]!=hw.data:
        raise ValueError("Captured source does not match model, batch and hardware")
    capture=json.loads((source/"attention-capture.json").read_text())
    if s not in capture["contexts"]: raise ValueError("No captured causal prefix for requested context")
    data=np.load(source/"numerical.npz");inputs=np.load(source/"attention-inputs.npz")
    k=np.array(data["k"][layer,:,:,:s,:],copy=True);v=np.array(data["v"][layer,:,:,:s,:],copy=True)
    q=np.array(inputs[f"q_s{s}_l{layer}"],copy=True);prob=np.array(inputs[f"p_s{s}_l{layer}"],copy=True)
    data.close();inputs.close()
    proof=[{"request":i,"k_nonzero":int(np.count_nonzero(k[i])),
            "v_nonzero":int(np.count_nonzero(v[i])),"q_nonzero":int(np.count_nonzero(q[i])),
            "prob_nonzero":int(np.count_nonzero(prob[i]))} for i in range(b)]
    if not all(all(v>0 for key,v in r.items() if key!="request") for r in proof):
        raise ValueError("Absent or zero captured request")
    backend=Gem5Backend(hw,root);stats=Statistics(backend)
    ex=PaiseExecutor(spec,hw,backend,stats,"paise",b,s,"as_av",sr["pim_kv_capacity"])
    ex.plan={i:{"attention_scores":"pim","attention_values":"pim"} if i==layer else {}
             for i in range(spec.layers)}
    ex.layout_types={"attention_scores":Layout,"attention_values":ColumnSequentialLayout}
    ex.layout_specs={"attention_scores":(b*spec.heads,ex.kv_capacity,spec.head_dim,hw.pim["channels"],4),
                     "attention_values":(b*spec.heads,spec.head_dim,ex.kv_capacity,hw.pim["channels"],1)}
    cache=KVCache(spec,b,s)
    cache.k[layer,:,:,:s-1,:]=k[:,:,:s-1,:];cache.v[layer,:,:,:s-1,:]=v[:,:,:s-1,:]
    cache.length=s-1
    init_start=backend.now();ex.initialize(None,cache);init_ticks=backend.now()-init_start
    oracle=PIMArithmeticReference();oracle.phase="decode"
    expected={"AS":oracle.scores(layer,k,q),"AV":oracle.values(layer,v,prob)}
    gpu={
      "AS":hw.cost((b*spec.heads*(s*spec.head_dim+spec.head_dim))*2,b*spec.heads*s*2,
                    3*b*spec.heads*s*spec.head_dim,math.ceil(b*spec.heads*s/4)).upper_ticks,
      "AV":hw.cost(b*spec.heads*(s*spec.head_dim+s)*2,b*spec.heads*spec.head_dim*2,
                    3*b*spec.heads*s*spec.head_dim,math.ceil(b*spec.heads*spec.head_dim/4)).upper_ticks}
    rows=[];verified=0
    for rep in range(a.warmup+a.reference+a.samples):
        phase="warmup" if rep<a.warmup else "reference" if rep<a.warmup+a.reference else "sample"
        ex.set_phase("decode",rep);kv_start=backend.now()
        nk=k[:,:,s-1:s,:];nv=v[:,:,s-1:s,:]
        pastk,pastv=cache.write(layer,nk,nv,s-1)
        ex.kv_update(layer,nk,nv,s-1,cache)
        # Raw repetitions have fixed context; phase labels live in samples.csv.
        kv_ticks=backend.now()-kv_start;cache.length=s
        for op,fn in (("AS",lambda:ex.scores(layer,pastk,q)),
                      ("AV",lambda:ex.values(layer,pastv,prob))):
            start=backend.now();first=len(stats.events);got=fn();end=backend.now()
            events=stats.events[first:]
            if sum(e["duration_ticks"] for e in events)!=end-start:
                raise RuntimeError("Unaccounted or double-counted operator time")
            service=sum(e["duration_ticks"] for e in events if e["category"] in ("pim_compute","transfer","sync"))
            kernel=sum(e["duration_ticks"] for e in events if e["category"]=="pim_compute")
            if not np.array_equal(got.view(np.uint16),expected[op].view(np.uint16)):
                raise RuntimeError("Independent logical PIM FP16 reference mismatch")
            verified+=1
            rows.append({"phase":phase,"repetition":rep,"sample_index":rep-a.warmup-a.reference+1,
                         "batch":b,"context":s,"layer":layer,"operator":op,
                         "pim_service_ticks":service,"pim_kernel_ticks":kernel,
                         "operator_ticks":end-start,"dla_resource_model_ticks":end-start-service,
                         "gpu_resource_model_ticks":gpu[op],"kv_update_ticks":kv_ticks,
                         "numerical_bitwise_passed":True,"tick_hz":hw.tick_hz})
        if rep%8==0 or rep==a.warmup+a.reference+a.samples-1:
            print("R2C2_PROGRESS",b,s,phase,rep,"wall",round(time.monotonic()-wall,2),flush=True)
    csv_write(out/"samples.csv",rows);csv_write(out/"operators.csv",stats.events)
    shapes={name:{"physical_rows":lay.physical_rows,"physical_cols":lay.physical_cols,
                  "resident_bytes":lay.physical_bytes} for (l,name),lay in ex.layouts.items()}
    dump(out/"result.json",{
      "status":"passed","model":spec.name,"sampled_layers":[layer],"batch":b,"context":s,
      "samples_per_operator":a.samples,"reference_per_operator":a.reference,"warmup":a.warmup,
      "independent_fp16_checks":verified,"all_checks_bitwise":True,"request_proof":proof,
      "tick_hz":hw.tick_hz,"pim_cycle_ticks":hw.pim["cycle_ticks"],"hardware":hw.data,
      "layout":"unchanged PAISE K Interleaving / V ColumnSequential",
      "kv_reservation":ex.kv_capacity,"physical_shapes":shapes,"initialization_ticks_excluded":init_ticks,
      "wall_seconds":time.monotonic()-wall,"source":str(source),
      "source_sha256":{n:digest(source/n) for n in
            ("result.json","attention-capture.json","numerical.npz","attention-inputs.npz")},
      "scope":"repeated fixed-state attention block using captured pretrained nonzero data; NOT autoregressive token generation",
      "pim_timing":"actual gem5/PIMSimulator transactions and kernel service",
      "gpu_and_dla_timing":"existing declared resource model, not measured MI100",
      "no_atu":True,"no_remapping":True,"no_llm_ptp_e2e":True})
    backend.dump_stats()
    print("R2C2_CASE_PASSED",b,s,verified,flush=True)
