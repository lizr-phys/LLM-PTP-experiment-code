"""Actual device-selection experiment; pretrained layer-0 attention fragments."""
import argparse,csv,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from .r2c2_grid import sha,dump
from .r2c2_feedback import EMAFeedback

OPS=("AS","AV")
NAMES={"AS":"attention_scores","AV":"attention_values"}

def first_switch(lam,q,theta,window=8,initial=1.0):
    """First GPU observation for an initially-PIM, upward monotone ideal chain."""
    if initial>=theta:return 1
    if q<theta:return None
    if q==theta:return None  # asymptotic approach from below
    ratio=(q-theta)/(q-initial)
    n=max(1,math.ceil(math.log(ratio)/math.log(lam)-1e-12))
    return window+n

def prepare(root,out,seeds,max_batch=32,length=1024):
    from .model import SPECS,Transformer,FunctionalExecutor
    from .pretrained import GPT2Weights
    cfg=json.loads((root/"results/m1-batch-20261022/study.json").read_text())
    case=Path(cfg["cases"]["1"]["paise"])
    args=json.loads((case/"config.json").read_text())["arguments"]
    weights=GPT2Weights(root/args["weights_dir"]);spec=SPECS["gpt2_small"]
    model=Transformer(spec,7,FunctionalExecutor(),weights=weights)
    embedding=weights.get("token_embedding",(spec.vocab,spec.hidden))
    position=weights.get("position_embedding",(spec.max_sequence,spec.hidden))
    records=[]
    for seed in seeds:
        dest=out/f"seed{seed}.npz"
        if dest.exists():raise ValueError("Never overwrite input")
        allq=[];allk=[];allv=[];tokens=[]
        for request in range(max_batch):
            rng=np.random.default_rng(np.random.SeedSequence([seed,request,20261029]))
            ids=rng.integers(0,spec.vocab,size=(1,length),dtype=np.int64)
            x=(embedding[ids].astype(np.float32)+position[:length]).astype(np.float16)
            norm=model.normalize(x,0,"attention")
            qkv=model.exec.linear("qkv",0,norm,model.weight(0,"qkv",3*spec.hidden,spec.hidden),
                                 **model.linear_parameters(0,"qkv"))
            qkv=qkv.reshape(1,length,3,spec.heads,spec.head_dim)
            q,k,v=[qkv[:,:,i].transpose(0,2,1,3).copy() for i in range(3)]
            allq.append(q);allk.append(k);allv.append(v);tokens.append(ids)
        np.savez(dest,q=np.concatenate(allq),k=np.concatenate(allk),v=np.concatenate(allv),
                 token_ids=np.concatenate(tokens))
        records.append(dict(seed=seed,path=str(dest),sha256=sha(dest),
            max_batch=max_batch,length=length,weights_sha256=weights.sha256,
            input_kind="independent seeded random token contexts; pretrained GPT2 layer0",
            full_model_generation=False,matched_batch_prefix=True))
        print("CL_INPUT",seed,flush=True)
    dump(out/"inputs.json",records)

class AttentionBlock:
    def __init__(self,root,fixture,hw,batch,context,capacity):
        from .model import SPECS,KVCache
        from .statistics import Statistics
        from .experiment import PaiseExecutor
        from .backend import Gem5Backend
        from .layout import Layout,ColumnSequentialLayout
        from replay_pim_fp16 import PIMArithmeticReference
        self.hw=hw;self.b=batch;self.context=context;self.capacity=capacity
        self.oracle=PIMArithmeticReference();self.oracle.phase="decode"
        with np.load(fixture) as data:
            self.k=data["k"][:batch].copy();self.v=data["v"][:batch].copy()
            self.q=data["q"][:batch].copy()
        if not context<=capacity<=self.k.shape[2]:raise ValueError("Invalid capacity")
        spec=SPECS["gpt2_small"]
        self.backend=Gem5Backend(hw,root);self.stats=Statistics(self.backend)
        self.ex=PaiseExecutor(spec,hw,self.backend,self.stats,"paise",batch,context,"as_av",capacity)
        self.cache=KVCache(spec,batch,capacity);self.cache.length=context-1
        self.cache.k[0,:,:,:context-1]=self.k[:,:,:context-1]
        self.cache.v[0,:,:,:context-1]=self.v[:,:,:context-1]
        self.ex.plan={i:({NAMES[op]:"pim" for op in OPS} if i==0 else {}) for i in range(spec.layers)}
        self.ex.layout_types={NAMES["AS"]:Layout,NAMES["AV"]:ColumnSequentialLayout}
        self.ex.layout_specs={NAMES["AS"]:(batch*12,capacity,64,hw.pim["channels"],4),
                              NAMES["AV"]:(batch*12,64,capacity,hw.pim["channels"],1)}
        before=self.backend.now();self.ex.initialize(None,self.cache)
        self.init_ticks=self.backend.now()-before;self.stats.events.clear()
        self.checks=Counter();self.prepared={};self.expected={}
    def gpu_cost(self,op,s):
        b=self.b;h=12;d=64
        if op=="AS":return self.hw.cost(b*h*(s*d+d)*2,b*h*s*2,3*b*h*s*d,math.ceil(b*h*s/4))
        return self.hw.cost(b*h*(s*d+s)*2,b*h*d*2,3*b*h*s*d,math.ceil(b*h*d/4))
    def prediction_base(self,op,s,cal):
        # Same physical capacity: measured service + analytically traced DLA delta.
        # Only completed independent reference data and current geometry are used.
        lay=self.ex.layouts[(0,NAMES[op])]
        def dla_at(context):
            size=self.b*12*(64 if op=="AS" else context)*2
            active=context if op=="AS" else None
            return (self.ex.estimate_transform(lay,size,"input").upper_ticks+
                    self.ex.estimate_transform(lay,0,"output",active).upper_ticks)
        return cal["means_ticks"][op]+dla_at(s)-dla_at(cal["context"])
    def numerical(self,op,s,query,resource):
        k=self.k[:,:,:s];v=self.v[:,:,:s]
        if resource=="pim":
            return self.oracle.scores(0,k,query) if op=="AS" else self.oracle.values(0,v,query)
        if op=="AS":
            return np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),query.astype(np.float32),
                             optimize=True).astype(np.float16)
        return np.einsum("bhts,bhsd->bhtd",query.astype(np.float32),v.astype(np.float32),
                         optimize=True).astype(np.float16)
    def step(self,index,s,resources):
        from .model import softmax
        ex=self.ex;hw=self.hw;backend=self.backend;self.stats.events.clear()
        ex.set_phase("decode",index)
        # A resident PIM mirror is maintained for every policy, including GPU selections.
        # Both AS and AV are marked PIM only during maintenance, then actual choices apply.
        ex.plan[0]={NAMES[o]:"pim" for o in OPS}
        start=backend.now()
        ex.kv_update(0,self.k[:,:,s-1:s],self.v[:,:,s-1:s],s-1,self.cache)
        maintenance=backend.now()-start
        maintenance_events=list(self.stats.events)
        q=self.q[:,:,s-1:s];rows=[];prob=None
        for op in OPS:
            resource=resources[op];name=NAMES[op];ex.plan[0][name]=resource
            query=q if op=="AS" else prob
            before=backend.now();offset=len(self.stats.events)
            key=(op,s,resources["AS"] if op=="AV" else "any",resource)
            if resource=="gpu":
                got=self.numerical(op,s,query,resource)
                self.stats.gpu(name,"gpu_compute",0,self.gpu_cost(op,s))
                # Separate direct FP32 matmul reference verifies actual selected GPU branch.
                if op=="AS":
                    ref=np.matmul(self.k[:,:,:s].astype(np.float32),
                                  query.transpose(0,1,3,2).astype(np.float32)).transpose(0,1,3,2).astype(np.float16)
                else:
                    ref=np.matmul(query.astype(np.float32),self.v[:,:,:s].astype(np.float32)).astype(np.float16)
                # FP32 contraction order can differ slightly; use explicit published tolerance.
                if not np.allclose(got,ref,rtol=.002,atol=.002):raise ValueError("GPU numeric reference mismatch")
                self.checks["gpu_numerical"]+=1
            else:
                lay=ex.layouts[(0,name)]
                if op=="AS":
                    queries=query[:,:,0,:].reshape(self.b*12,64);active=s
                else:
                    queries=np.zeros((self.b*12,self.capacity),np.float16)
                    queries[:,:s]=query[:,:,0,:].reshape(self.b*12,s);active=None
                cache_key=(op,s,resources["AS"] if op=="AV" else "any")
                if cache_key not in self.prepared:
                    direct=lay.inputs(queries)
                    traced=ex.dla_inputs(lay,queries,s if op=="AV" else None)
                    if not np.array_equal(direct.view(np.uint16),traced.view(np.uint16)):
                        raise ValueError("Cached transform not equivalent")
                    self.prepared[cache_key]=(direct,ex.estimate_transform(lay,query.nbytes,"input"),
                                              ex.estimate_transform(lay,0,"output",active))
                    self.checks["transform_equivalence"]+=1
                inp,prep,reduce=self.prepared[cache_key]
                self.stats.gpu(name+".input","dla",0,prep)
                raw,cycles=ex.io_event(name,"pim_compute",0,
                    lambda:backend.run("0."+name,inp),
                    fields=dict(input_upload_bytes=inp.nbytes,result_transfer_bytes=lay.physical_rows*32))
                self.stats.gpu(name+".output","dla",0,reduce)
                got=lay.reduce(raw,active).reshape(self.b,12,1,s if op=="AS" else 64)
                if key not in self.expected:self.expected[key]=self.numerical(op,s,query,resource)
                if not np.array_equal(got.view(np.uint16),self.expected[key].view(np.uint16)):
                    raise ValueError("Actual PIM differs from independent logical FP16 reference")
                self.checks["pim_bitwise"]+=1
            duration=backend.now()-before
            events=self.stats.events[offset:]
            if duration!=sum(e["duration_ticks"] for e in events):raise ValueError("Operator timeline")
            counts=Counter()
            for e in events:counts[e["category"]]+=e["duration_ticks"]
            rows.append(dict(operator=op,resource=resource,context=s,actual_ticks=duration,
                             gpu_cost_ticks=self.gpu_cost(op,s).upper_ticks,**{c+"_ticks":counts[c] for c in
                             ("dla","pim_compute","transfer","sync","gpu_compute")}))
            if op=="AS":
                scaled=(got.astype(np.float32)/np.sqrt(64)).astype(np.float16)
                c=hw.elementwise("attention_scale",got.size,self.b*12,s)
                self.stats.gpu("attention_scale","gpu_compute",0,c)
                prob=softmax(scaled,np.ones((1,1,1,s),bool))
                c=hw.elementwise("softmax",prob.size,self.b*12,s)
                self.stats.gpu("softmax","gpu_compute",0,c)
        total=backend.now()-start
        if total!=sum(e["duration_ticks"] for e in self.stats.events):raise ValueError("Step exclusive sum")
        for e in self.stats.events:
            if e["end_tick"]<e["start_tick"]:raise ValueError("Negative duration")
        return rows,dict(step=index,context=s,total_ticks=total,maintenance_ticks=maintenance,
                         softmax_scale_ticks=total-maintenance-sum(x["actual_ticks"] for x in rows),
                         pim_bitwise_checks=self.checks["pim_bitwise"])
def run(argv):
    from .hardware import Hardware
    p=argparse.ArgumentParser()
    for n in ("root","input","output"):p.add_argument("--"+n,required=True)
    p.add_argument("--mode",choices=("calibration","fixed","online","calibrated"),required=True)
    p.add_argument("--reference");p.add_argument("--batch",type=int,required=True)
    p.add_argument("--context",type=int,required=True);p.add_argument("--capacity",type=int,required=True)
    p.add_argument("--samples",type=int,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--lambda-value",type=float,default=.8);p.add_argument("--bias",type=float,default=-.8)
    p.add_argument("--growth",action="store_true")
    a=p.parse_args(argv);root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/"observations.csv").exists():raise ValueError("Never overwrite raw evidence")
    if a.bias<=-1 or not .7<=a.lambda_value<=.9:raise ValueError("Bad parameter")
    if a.context+(a.samples-1 if a.growth else 0)>a.capacity:raise ValueError("Context overflow")
    begin=time.monotonic();hw=Hardware(root/"configs/hardware/gpu_trace_512.json")
    block=AttentionBlock(root,Path(a.input),hw,a.batch,a.context,a.capacity)
    cal=None;pred={};feedback={};theory=[]
    if a.mode!="calibration":
        cal=json.loads(Path(a.reference).read_text())
        if cal["status"]!="passed" or cal["batch"]!=a.batch or cal["context"]!=a.context or cal["capacity"]!=a.capacity:
            raise ValueError("Unqualified reference geometry")
        if cal["hardware_sha256"]!=sha(hw.path):raise ValueError("Reference hardware")
        for op in OPS:
            pred[op]=cal["means_ticks"][op]*(1+a.bias)
            q=1/(1+a.bias)
            feedback[op]=EMAFeedback(a.lambda_value,8,q if a.mode=="calibrated" else 1.)
            theta=block.gpu_cost(op,a.context).upper_ticks/pred[op]
            theory.append(dict(operator=op,q_reference=q,theta=theta,
                ideal_first_gpu_observation=(1 if q>=theta else None) if a.mode=="calibrated" else
                    (1 if 1>=theta else None) if a.mode=="fixed" else first_switch(a.lambda_value,q,theta),
                applicable="fixed context, zero disturbance; growth only initial-state comparison"))
        dump(out/"theory-before-sampling.json",dict(registered_before_formal_sampling=True,
             mode=a.mode,bias=a.bias,lambda_value=a.lambda_value,rows=theory,
             equations="eta_n=q+(eta0-q)*lambda^n; choose PIM iff eta_before*P0(s)<G(s)",
             growth_cost_scaling="P0(s)=(1+bias)*(reference mean at C0 + traced DLA(s)-traced DLA(C0)); service assumed constant at fixed capacity",
             no_future_timings_used=True))
    raw=[];steps=[];all_events=[];totals={op:[] for op in OPS}
    warmup=8
    # Warmup executes both PIM operators but is excluded from feedback and formal latency.
    for i in range(warmup):block.step(-warmup+i,a.context,{op:"pim" for op in OPS})
    sample_start=block.backend.now()
    obsfields=["step","operator","resource","context","actual_ticks","gpu_cost_ticks","predicted_ticks",
        "eta_before","eta_after","update","pim_observations","decision_margin_ticks","reference_error",
        "dla_ticks","pim_compute_ticks","transfer_ticks","sync_ticks","gpu_compute_ticks"]
    with (out/"observations.csv").open("w",newline="") as f,(out/"steps.csv").open("w",newline="") as sf,(out/"events.jsonl").open("w") as ef:
        w=csv.DictWriter(f,fieldnames=obsfields);w.writeheader();sw=None
        for index in range(a.samples):
            s=a.context+index if a.growth else a.context
            priors={};resources={};p0={}
            for op in OPS:
                if cal:
                    p0[op]=(1+a.bias)*block.prediction_base(op,s,cal)
                    priors[op]=feedback[op].eta
                    resources[op]="pim" if priors[op]*p0[op]<block.gpu_cost(op,s).upper_ticks else "gpu"
                else:resources[op]="pim"
            rr,step=block.step(index+1,s,resources)
            for row in rr:
                op=row["operator"];totals[op].append(row["actual_ticks"])
                before=priors.get(op)
                if cal and row["resource"]=="pim" and a.mode!="fixed":
                    feedback[op].observe(row["actual_ticks"],p0[op])
                fb=feedback.get(op)
                row.update(step=index+1,predicted_ticks=p0.get(op),eta_before=before,
                    eta_after=fb.eta if fb else None,update=fb.updates if fb else 0,
                    pim_observations=fb.observations if fb else 0,
                    decision_margin_ticks=(row["gpu_cost_ticks"]-before*p0[op]) if cal else None,
                    reference_error=fb.eta*(1+a.bias)-1 if fb else None)
                w.writerow(row);raw.append(row)
            if sw is None:sw=csv.DictWriter(sf,fieldnames=list(step));sw.writeheader()
            sw.writerow(step);steps.append(step)
            for e in block.stats.events:ef.write(json.dumps(e)+"\n")
            if (index+1)%8==0 or index+1==a.samples:
                f.flush();sf.flush();ef.flush()
                dump(out/"progress.json",dict(completed=index+1,planned=a.samples,mode=a.mode,
                     batch=a.batch,context=s,wall_seconds=time.monotonic()-begin))
                print("CL_PROGRESS",a.mode,a.batch,s,index+1,a.samples,round(time.monotonic()-begin,1),flush=True)
    formal=block.backend.now()-sample_start
    if formal!=sum(x["total_ticks"] for x in steps):raise ValueError("Formal timeline mismatch")
    report=dict(status="passed",mode=a.mode,batch=a.batch,context=a.context,capacity=a.capacity,
        seed=a.seed,growth=a.growth,samples=a.samples,warmup=warmup,bias=a.bias,lambda_value=a.lambda_value,
        tick_hz=hw.tick_hz,formal_ticks=formal,initialization_ticks=block.init_ticks,
        input_sha256=sha(a.input),hardware_sha256=sha(hw.path),checks=dict(block.checks),
        wall_seconds=time.monotonic()-begin,source_scope="pretrained GPT2 layer0 attention fragment",
        full_model_generation=False,resident_mirror_maintained_on_all_steps=True,
        gpu_timing="existing architectural estimate; not device measurement",
        scheduler_timing_overhead_simulated=False,placement_actually_controls_execution=True,
        unchosen_PIM_latency_observed=False,operator_cost_includes="DLA input/output + real PIM service, or GPU architectural compute",
        initialization_excluded_from_formal_ticks=True,
        formula_scope="dimensioned per-call specialization of Algorithm1; not original calibrated PAISE incentive",
        timing_status=hw.timing_status,resources={op:dict(Counter(r["resource"] for r in raw if r["operator"]==op)) for op in OPS})
    if cal:report["reference_sha256"]=sha(a.reference)
    if a.mode=="calibration":
        means={op:float(np.mean(v)) for op,v in totals.items()}
        quarters={op:[float(np.mean(x)) for x in np.array_split(v,4)] for op,v in totals.items()}
        spreads={op:(max(v)-min(v))/means[op] for op,v in quarters.items()}
        report.update(means_ticks=means,quarter_means_ticks=quarters,quarter_relative_spread=spreads,
                      calibration_precision_gate=.002)
        if any(x>.002 for x in spreads.values()):report["status"]="calibration_precision_gate_failed"
    block.backend.dump_stats();dump(out/"result.json",report)
    if report["status"]!="passed":raise ValueError(report["status"])
