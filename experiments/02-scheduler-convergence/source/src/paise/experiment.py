"""Full decoding graph: functional tensors plus event-queue resource timing."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
from .model import SPECS,Transformer,KVCache,FunctionalExecutor,check_decode_workload
from .layout import Layout,ColumnSequentialLayout
from .hardware import Hardware
from .scheduler import StaticScheduler
from .statistics import Statistics
from .backend import Gem5Backend
from .paper import PAPER_POLICIES,attention_experiment_plan

class PaiseExecutor(FunctionalExecutor):
    def __init__(self,spec,hw,backend,stats,mode,batch,input_length,offload_policy="auto",pim_kv_capacity=None):
        super().__init__()
        self.spec=spec;self.hw=hw;self.backend=backend;self.stats=stats
        self.mode=mode;self.batch=batch;self.input_length=input_length
        self.offload_policy=offload_policy
        self.kv_capacity=spec.max_sequence if pim_kv_capacity is None else pim_kv_capacity
        if not 0<self.kv_capacity<=spec.max_sequence:raise ValueError("Invalid PIM KV capacity")
        if mode!="gpu_only" and offload_policy=="auto" and self.kv_capacity!=spec.max_sequence:
            raise ValueError("Automatic paper scheduling requires the full model KV capacity")
        self.layouts={};self.plan={};self.profile={};self.initialized=False
        self.capture=None
    def set_phase(self,phase,token=-1):
        self.phase=phase;self.token=token;self.stats.phase=phase;self.stats.token=token
    def gpu_op(self,name,layer,x,**extra):
        super().gpu_op(name,layer,x,**extra)
        if self.spec.architecture=="llama" and name=="norm_attention" and layer%8==0:
            print("LLAMA_PROGRESS",self.phase,"token",self.token,"layer",layer,flush=True)
        rows=int(np.prod(x.shape[:-1]))
        cost_name="rms_norm" if name.startswith("norm") and self.spec.architecture=="llama" else name
        cost=self.hw.elementwise(cost_name,extra.get("elements",x.size),rows,x.shape[-1],
                                 extra.get("read_bytes"),extra.get("write_bytes"))
        self.stats.gpu(name,"kv_update" if name=="kv_update" else "gpu_compute",layer,cost)
    def gpu_linear(self,name,layer,x,w,bias=None):
        y=np.matmul(x.astype(np.float32),w.astype(np.float32).T)
        if bias is not None:y+=bias.astype(np.float32)
        y=y.astype(np.float16)
        self.stats.gpu(name,"gpu_compute",layer,self.hw.linear(w.shape[0],w.shape[1],
                                                            int(np.prod(x.shape[:-1])),with_bias=bias is not None))
        return y
    def is_pim(self,name,layer):
        return self.phase=="decode" and self.mode!="gpu_only" and self.plan.get(
            layer,{}).get(name)=="pim"
    def io_event(self,name,category,layer,fn,fields=None,kind="run"):
        start=self.backend.now();value=fn();end=self.backend.now()
        cycles=value[1] if kind=="run" else value
        cycle=self.hw.pim["cycle_ticks"]
        measured=[int(c)*cycle for c in cycles]
        # Reconstruct strictly serialized phases; any queue/alignment wait is sync.
        useful=sum(measured)
        if useful>end-start:raise RuntimeError("Backend component durations exceed elapsed time")
        cursor=start
        if end-start>useful:
            delta=end-start-useful
            self.stats.record(name+".wait","sync",layer,cursor,cursor+delta)
            cursor+=delta
        labels={0:("load","transfer"),1:("kernel","pim_compute"),
                2:("readback","transfer"),3:("rmw_read","transfer"),
                5:("merge","dla"),4:("write","transfer")}
        order=[0,1,2] if kind in ("run","load") else [3,5,4]
        for index in order:
            delta=measured[index]
            supplied=fields or {}
            zero_merge=(index==5 and supplied.get("idealized_dla") and
                        supplied.get("rmw_read_bytes",0)>0)
            if delta or zero_merge:
                suffix,cat=labels[index]
                data=dict(backend_cycles=cycles[index])
                if kind=="run":
                    if index==1:
                        data["input_upload_bytes"]=supplied.get("input_upload_bytes",0)
                    elif index==2:
                        data["read_bytes"]=supplied.get("result_transfer_bytes",0)
                elif kind=="load":
                    data["write_bytes"]=supplied.get("write_bytes",0)
                elif index==3:
                    data["read_bytes"]=supplied.get("rmw_read_bytes",0)
                elif index==4:
                    data["write_bytes"]=supplied.get("write_bytes",0)
                elif index==5:
                    data["read_bytes"]=supplied.get("rmw_read_bytes",0)
                    data["write_bytes"]=supplied.get("rmw_read_bytes",0)
                    data["idealized"]=bool(supplied.get("idealized_dla",False))
                    if "gpu_trace_json" in supplied:
                        data["gpu_trace_json"]=supplied["gpu_trace_json"]
                if "logical_new_bytes" in supplied:
                    data["logical_new_bytes"]=supplied["logical_new_bytes"]
                self.stats.record(name+"."+suffix,cat,layer,cursor,cursor+delta,**data)
                cursor+=delta
        if cursor!=end:raise RuntimeError("PIM timeline reconstruction failed")
        return value
    def estimate_transform(self,layout,source_bytes,kind,active_rows=None,bias_bytes=0):
        if self.hw.dla_model is not None:
            if kind=="input":
                columns=source_bytes//(layout.matrices*2)
                _,detail=self.hw.dla_model.inputs(layout,None,columns,execute=False)
            else:
                _,detail=self.hw.dla_model.reduce(layout,None,active_rows,
                    execute=False,bias_present=bool(bias_bytes))
            return self.hw.trace_cost(detail)
        if kind=="input":
            cost=self.hw.dla(source_bytes,layout.physical_rows//64*layout.physical_cols,
                             layout.physical_rows//64*layout.physical_cols*2)
        else:
            rows=layout.rows if active_rows is None else active_rows
            logical=layout.matrices*rows
            reads=layout.output_words(rows)*32
            cost=self.hw.cost(reads+bias_bytes,logical*2,logical*(layout.reduction_terms*2+9)+(logical if bias_bytes else 0),
                              math.ceil(logical/256))
        return cost
    def transform_cost(self,name,layer,layout,source_bytes,kind,active_rows=None,bias_bytes=0):
        cost=self.estimate_transform(layout,source_bytes,kind,active_rows,bias_bytes)
        self.stats.gpu(name,"dla",layer,cost,self.mode=="ideal" and self.phase=="decode")
    def dla_inputs(self,layout,queries,active_cols=None):
        if self.hw.dla_model is None:return layout.inputs(queries)
        return self.hw.dla_model.inputs(layout,queries,active_cols)[0]
    def dla_reduce(self,layout,partials,active_rows=None,bias=None):
        if self.hw.dla_model is None:return layout.reduce(partials,active_rows,bias)
        return self.hw.dla_model.reduce(layout,partials,active_rows,bias)[0]
    def dla_update(self,layout,position,values,kind):
        if self.hw.dla_model is not None:
            (words,masks,data),detail=self.hw.dla_model.prepare_update(layout,position,kind,values)
            prep=self.hw.trace_cost(detail)
            merge=self.hw.trace_cost(self.hw.dla_model.merge(masks))
        else:
            words,masks,data=(layout.k_update(position,values) if kind=="k" else layout.v_update(position,values))
            partial=sum(mask!=65535 for mask in masks)
            prep=self.hw.dla(values.nbytes,values.size,len(data)*2)
            merge=self.hw.cost(partial*32,partial*32,partial*16*4,
                               max(1,math.ceil(partial*16/256)),descriptor=False)
        return words,masks,data,prep,merge
    def linear(self,name,layer,x,w,bias=None):
        self.note(name,layer,x.shape,weight_shape=list(w.shape))
        if not self.is_pim(name,layer):return self.gpu_linear(name,layer,x,w,bias)
        layout=self.layouts[(layer,name)]
        queries=x.reshape(self.batch,w.shape[1])
        inputs=self.dla_inputs(layout,queries)
        self.transform_cost(name+".input",layer,layout,queries.nbytes,"input")
        partial,cycles=self.io_event(name,"pim_compute",layer,
            lambda:self.backend.run(f"{layer}.{name}",inputs),
            fields=dict(input_upload_bytes=inputs.nbytes,
                        result_transfer_bytes=layout.physical_rows*32))
        self.transform_cost(name+".output",layer,layout,0,"output",bias_bytes=bias.nbytes if bias is not None else 0)
        biases=None if bias is None else np.broadcast_to(bias,(self.batch,layout.rows))
        return self.dla_reduce(layout,partial,bias=biases).reshape(x.shape[:-1]+(w.shape[0],))
    def scores(self,layer,k,q):
        self.note("attention_scores",layer,k.shape)
        if self.capture is not None:self.capture.scores(layer,k,q,self.phase)
        if not self.is_pim("attention_scores",layer):
            result=np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),q.astype(np.float32),
                             optimize=True).astype(np.float16)
            b,h,s,d=k.shape;t=q.shape[2]
            cost=self.hw.cost((b*h*(s*d+t*d))*2,b*h*t*s*2,3*b*h*t*s*d,
                              math.ceil(b*h*t*s/4))
            self.stats.gpu("attention_scores","gpu_compute",layer,cost)
            return result
        layout=self.layouts[(layer,"attention_scores")]
        queries=q[:,:,0,:].reshape(self.batch*self.spec.heads,self.spec.head_dim)
        inputs=self.dla_inputs(layout,queries)
        self.transform_cost("as.input",layer,layout,queries.nbytes,"input")
        partial,cycles=self.io_event("as","pim_compute",layer,
            lambda:self.backend.run(f"{layer}.attention_scores",inputs),
            fields=dict(input_upload_bytes=inputs.nbytes,result_transfer_bytes=layout.physical_rows*32))
        s=k.shape[2]
        self.transform_cost("as.output",layer,layout,0,"output",s)
        return self.dla_reduce(layout,partial,s).reshape(self.batch,self.spec.heads,1,s)
    def values(self,layer,v,prob):
        self.note("attention_values",layer,v.shape)
        if self.capture is not None:self.capture.values(layer,v,prob,self.phase)
        if not self.is_pim("attention_values",layer):
            result=np.einsum("bhts,bhsd->bhtd",prob.astype(np.float32),v.astype(np.float32),
                            optimize=True).astype(np.float16)
            b,h,s,d=v.shape;t=prob.shape[2]
            cost=self.hw.cost(b*h*(s*d+t*s)*2,b*h*t*d*2,3*b*h*t*s*d,
                              math.ceil(b*h*t*d/4))
            self.stats.gpu("attention_values","gpu_compute",layer,cost)
            return result
        layout=self.layouts[(layer,"attention_values")]
        queries=np.zeros((self.batch*self.spec.heads,self.kv_capacity),np.float16)
        queries[:,:prob.shape[-1]]=prob[:,:,0,:].reshape(self.batch*self.spec.heads,-1)
        inputs=self.dla_inputs(layout,queries,prob.shape[-1])
        self.transform_cost("av.input",layer,layout,prob.nbytes,"input")
        partial,cycles=self.io_event("av","pim_compute",layer,
            lambda:self.backend.run(f"{layer}.attention_values",inputs),
            fields=dict(input_upload_bytes=inputs.nbytes,result_transfer_bytes=layout.physical_rows*32))
        self.transform_cost("av.output",layer,layout,0,"output")
        return self.dla_reduce(layout,partial).reshape(self.batch,self.spec.heads,1,self.spec.head_dim)
    def kv_update(self,layer,k,v,start,cache):
        super().kv_update(layer,k,v,start,cache)
        self.stats.gpu("kv.canonical","kv_update",layer,
                       self.hw.cost(k.nbytes+v.nbytes,k.nbytes+v.nbytes,
                                    k.size+v.size,math.ceil((k.size+v.size)/256)))
        if self.phase!="decode" or self.mode=="gpu_only":return
        for name,values,kind in [
            ("attention_scores",k[:,:,0,:].reshape(-1,self.spec.head_dim),"k"),
            ("attention_values",v[:,:,0,:].reshape(-1,self.spec.head_dim),"v")]:
            if not self.is_pim(name,layer):continue
            layout=self.layouts[(layer,name)]
            words,masks,data,prep,merge=self.dla_update(layout,start,values,kind)
            partial=sum(mask!=65535 for mask in masks)
            self.stats.gpu(f"kv.{kind}.index","dla",layer,prep,self.mode=="ideal")
            # Ideal retains the exact words, masks, real RMW reads and writes.
            # Only GPU layout/index/merge duration is idealized; no bank oracle.
            self.io_event(f"kv.{kind}","transfer",layer,
                lambda:self.backend.update(f"{layer}.{name}",words,masks,data,
                    0 if self.mode=="ideal" else merge.upper_ticks),
                fields=dict(write_bytes=len(words)*32,rmw_read_bytes=partial*32,
                            logical_new_bytes=values.nbytes,
                            idealized_dla=self.mode=="ideal",
                            **({"gpu_trace_json":json.dumps(merge.trace,sort_keys=True)} if merge.trace else {})),kind="update")
    def geometry(self):
        s=self.spec;b=self.batch;c=self.hw.pim["channels"]
        fc={"qkv":(3*s.hidden,s.hidden),"projection":(s.hidden,s.hidden),
            "ffn_up":(s.intermediate,s.hidden),"ffn_down":(s.hidden,s.intermediate)}
        if s.architecture=="llama":fc["ffn_gate"]=(s.intermediate,s.hidden)
        layouts={n:Layout(b,m,k,c,1) for n,(m,k) in fc.items()}
        layouts["attention_scores"]=Layout(b*s.heads,self.kv_capacity,s.head_dim,c,4)
        layouts["attention_values"]=ColumnSequentialLayout(b*s.heads,s.head_dim,self.kv_capacity,c,1)
        return layouts
    def calibrate(self,layout,operator):
        family=operator if operator.startswith("attention") else "fc"
        key=(layout.physical_rows,layout.physical_cols,family)
        if key in self.profile:return self.profile[key]
        # Real nonzero fixture, exact dyadic reference. This is timing calibration,
        # explicitly distinct from the decoding tensors that follow.
        layout.image.fill(np.float16(1/512))
        load=self.backend.load("profile",layout)
        inputs=np.full((layout.physical_rows//64,layout.physical_cols),np.float16(1/16))
        samples=[]
        for _ in range(2):
            partial,cycles=self.backend.run("profile",inputs)
            got=partial.view(np.float16).reshape(-1,16).sum(axis=1,dtype=np.float32)
            error=float(np.max(np.abs(got-layout.physical_cols/8192)))
            if error>0.001:raise RuntimeError(f"Nonzero profile numerical error {error}")
            samples.append(list(cycles))
        kv_samples=[];kv_prep=None
        if operator.startswith("attention"):
            values=np.full((layout.matrices,self.spec.head_dim),np.float16(1/1024))
            for step in range(2):
                position=min(self.input_length-1+step,self.spec.max_sequence-1)
                kind="k" if operator=="attention_scores" else "v"
                words,masks,data,kv_prep,merge=self.dla_update(layout,position,values,kind)
                update=self.backend.update("profile",words,masks,data,merge.upper_ticks)
                kv_samples.append(list(update))
                partial,_=self.backend.run("profile",inputs)
                got=partial.view(np.float16).reshape(-1,16).sum(axis=1,dtype=np.float32)
                expected=layout.image.sum(axis=1,dtype=np.float32)/16
                error=float(np.max(np.abs(got-expected)))
                if error>0.001:raise RuntimeError(f"KV profile readback error {error}")
        result=dict(shape=list(key[:2]),operator_family=family,load_cycles=load[0],
                    kv_update_samples=kv_samples,kv_prep=kv_prep.as_dict() if kv_prep else None,
                    samples=samples,passed=True,
                    data_kind="nonzero_dyadic_timing_fixture")
        self.profile[key]=result;self.backend.clear();layout.image.fill(0)
        return result
    def make_plan(self):
        print("M1_PROGRESS profile.begin",flush=True)
        layouts=self.geometry()
        self.layout_types={name:type(layout) for name,layout in layouts.items()}
        if self.offload_policy!="auto":
            self.layout_specs={name:(l.matrices,l.rows,l.cols,l.channels,l.group)
                               for name,l in layouts.items()}
            plan=attention_experiment_plan(self.spec,self.hw,layouts,self.offload_policy)
            self.plan=plan["plan"]
            print("PAISE_PAPER_PLAN",json.dumps(plan),flush=True)
            return plan
        scheduler=StaticScheduler(self.spec,self.hw,self.input_length,self.batch)
        decisions=[]
        average=(self.input_length+self.spec.max_sequence)//2
        for name,layout in layouts.items():
            print("M1_PROGRESS profile",name,layout.physical_rows,layout.physical_cols,flush=True)
            profile=self.calibrate(layout,name)
            pim=np.median([c[1]+c[2] for c in profile["samples"]])*self.hw.pim["cycle_ticks"]
            load=profile["load_cycles"]*self.hw.pim["cycle_ticks"]
            if name.startswith("attention"):
                rows=average if name=="attention_scores" else self.spec.head_dim
                cols=self.spec.head_dim if name=="attention_scores" else average
                mat=self.batch*self.spec.heads
                gpu=self.hw.cost(mat*(rows*cols+cols)*2,mat*rows*2,
                                  3*mat*rows*cols,math.ceil(mat*rows/4)).upper_ticks
                update=np.median([sum(c) for c in profile["kv_update_samples"]])*self.hw.pim["cycle_ticks"]
                query_bytes=mat*(self.spec.head_dim if name=="attention_scores" else average)*2
                runtime=update+profile["kv_prep"]["upper_ticks"]
                runtime+=self.estimate_transform(layout,query_bytes,"input").upper_ticks
                runtime+=self.estimate_transform(layout,0,"output",rows).upper_ticks
                source=(self.input_length-1)*mat*self.spec.head_dim*2
            else:
                gpu=self.hw.linear(layout.rows,layout.cols,self.batch).upper_ticks
                source=layout.matrices*layout.rows*layout.cols*2
                runtime=self.estimate_transform(layout,self.batch*layout.cols*2,"input").upper_ticks
                runtime+=self.estimate_transform(layout,0,"output").upper_ticks
            decisions.append(scheduler.decide(name,layout,gpu,pim,load,source,runtime))
        self.layout_specs={name:(l.matrices,l.rows,l.cols,l.channels,l.group)
                           for name,l in layouts.items()}
        plan=scheduler.allocate(decisions)
        self.plan={int(k):v for k,v in plan["plan"].items()}
        print("M1_PROGRESS plan",json.dumps(plan["plan"]),flush=True)
        return plan
    def initialize(self,model,cache):
        s=self.spec
        self.set_phase("initialization")
        for layer in range(s.layers):
            print("M1_PROGRESS initialize.layer",layer,flush=True)
            for name,resource in self.plan[layer].items():
                if resource!="pim":continue
                print("M1_PROGRESS initialize.tensor",layer,name,"pack.begin",flush=True)
                layout=self.layout_types[name](*self.layout_specs[name])
                if name=="attention_scores":
                    values=np.zeros((self.batch*s.heads,self.kv_capacity,s.head_dim),np.float16)
                    values[:,:cache.length,:]=cache.k[layer,:,:,:cache.length,:].reshape(
                        self.batch*s.heads,cache.length,s.head_dim)
                    source=cache.length*self.batch*s.heads*s.head_dim*2
                elif name=="attention_values":
                    values=np.zeros((self.batch*s.heads,s.head_dim,self.kv_capacity),np.float16)
                    values[:,:,:cache.length]=cache.v[layer,:,:,:cache.length,:].reshape(
                        self.batch*s.heads,cache.length,s.head_dim).transpose(0,2,1)
                    source=cache.length*self.batch*s.heads*s.head_dim*2
                else:
                    w=model.weight(layer,name,layout.rows,layout.cols)
                    values=np.broadcast_to(w,(self.batch,layout.rows,layout.cols))
                    source=values.size*2
                if self.hw.dla_model is None:
                    layout.pack(values)
                    cost=self.hw.dla(source,layout.image.size,layout.image.nbytes)
                else:
                    active_rows=cache.length if name=="attention_scores" else None
                    active_cols=cache.length if name=="attention_values" else None
                    # Empty prefill still needs zero padding, with no source reads.
                    if name.startswith("attention") and cache.length==0:
                        layout.image.fill(0)
                        detail=self.hw.dla_model.profile(
                            ("empty_pack",layout.image.size),
                            [self.hw.dla_model.clear_kernel(layout.image.size)])
                    else:
                        _,detail=self.hw.dla_model.pack(layout,values,active_rows,active_cols,
                                                       token_major=name=="attention_values")
                    cost=self.hw.trace_cost(detail)
                print("M1_PROGRESS initialize.tensor",layer,name,"pack.ready",flush=True)
                self.layouts[(layer,name)]=layout
                self.stats.gpu(name+".initial_dla","dla",layer,cost)
                self.io_event(name+".initial_store","transfer",layer,
                    lambda:self.backend.load(f"{layer}.{name}",layout),
                    fields=dict(write_bytes=layout.physical_bytes),kind="load")
                print("M1_PROGRESS initialize.tensor",layer,name,"load.done",flush=True)
        self.initialized=True

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=SPECS,required=True)
    p.add_argument("--weights-dir");p.add_argument("--prompt-ids")
    p.add_argument("--capture-contexts",help="Comma-separated causal attention snapshots for offline M3")
    p.add_argument("--pim-kv-capacity",type=int)
    p.add_argument("--offload-policy",choices=PAPER_POLICIES,default="auto")
    p.add_argument("--hardware",required=True);p.add_argument("--mode",choices=["gpu_only","paise","ideal"],required=True)
    p.add_argument("--input-length",type=int,required=True);p.add_argument("--output-length",type=int,required=True)
    p.add_argument("--batch-size",type=int,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output-dir",required=True);p.add_argument("--root-dir",required=True)
    a=p.parse_args(argv);out=Path(a.output_dir);root=Path(a.root_dir);spec=SPECS[a.model]
    hw=Hardware(a.hardware);backend=Gem5Backend(hw,root,enable_pim=a.mode!="gpu_only");stats=Statistics(backend)
    executor=PaiseExecutor(spec,hw,backend,stats,a.mode,a.batch_size,a.input_length,a.offload_policy,a.pim_kv_capacity)
    if a.capture_contexts:
        from .attention_capture import AttentionCapture
        contexts=[int(value) for value in a.capture_contexts.split(",")]
        contexts+=list(range(a.input_length,a.input_length+a.output_length))
        if min(contexts)<1 or max(contexts)>a.input_length+a.output_length-1:
            raise ValueError("Capture contexts must fit actual model execution")
        executor.capture=AttentionCapture(contexts)
    weights=None
    if a.weights_dir:
        from .pretrained import GPT2Weights
        weights=GPT2Weights(a.weights_dir)
    model=Transformer(spec,a.seed,executor,weights=weights)
    rng=np.random.default_rng(a.seed)
    prompt=rng.integers(0,spec.vocab,(a.batch_size,a.input_length),dtype=np.int64)
    if a.prompt_ids:
        prompt=np.asarray(json.loads(Path(a.prompt_ids).read_text()),dtype=np.int64)
        if prompt.shape!=(a.batch_size,a.input_length) or np.any(prompt<0) or np.any(prompt>=spec.vocab):
            raise ValueError("Prompt IDs must match batch/input_length and vocabulary")
    cache=KVCache(spec,a.batch_size,a.input_length+a.output_length-1)
    if a.mode!="gpu_only":
        executor.set_phase("profile");plan=executor.make_plan()
    else:plan=dict(plan={},coefficient_basis="GPU-only has no offloading")
    executor.set_phase("prefill")
    if a.input_length>1:model.forward(prompt[:,:-1],cache)
    if a.mode!="gpu_only":executor.initialize(model,cache)
    executor.set_phase("decode");stats.start=backend.now()
    token=prompt[:,-1:];generated=[];logits_all=[];hidden_all=[];checks=[]
    for step in range(a.output_length):
        executor.set_phase("decode",step)
        logits=model.forward(token,cache)[:,-1,:]
        token=np.argmax(logits,axis=-1).astype(np.int64)[:,None]
        generated.append(token[:,0].copy());logits_all.append(logits.copy())
        hidden_all.append(model.last_hidden[:,0,:].copy())
        if cache.length!=a.input_length+step:raise RuntimeError("Incorrect KV growth")
        if not np.isfinite(logits).all() or not np.count_nonzero(logits):
            raise RuntimeError("Invalid/all-zero model logits")
        checks.append(dict(token=step,cache_length=cache.length,
                            nonzero_logits=int(np.count_nonzero(logits))))
        print("M1_TOKEN",step,"cache_length",cache.length,"tick",backend.now(),flush=True)
    stats.end=backend.now()
    workload=check_decode_workload(executor.calls,spec,a.output_length,a.input_length,a.batch_size)
    (out/"workload_calls.json").write_text(json.dumps(executor.calls,indent=2))
    timing=stats.finish(out)
    np.savez(out/"numerical.npz",prompt=prompt,tokens=np.stack(generated),
             logits=np.stack(logits_all),hidden=np.stack(hidden_all),
             k=cache.k[...,:cache.length,:],v=cache.v[...,:cache.length,:])
    result=dict(schema_version=1,status="executed",model=spec.as_dict(),mode=a.mode,
        offload_policy=a.offload_policy,pim_kv_capacity=executor.kv_capacity,
        generated_weight_shapes=model.weights.generated_shapes,
        peak_host_rss_kib=__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss,
        seed=a.seed,batch=a.batch_size,input_length=a.input_length,output_length=a.output_length,
        data_kind="pretrained_gpt2_fp16" if weights else "deterministic_untrained_full_shape",
        weight_generation="pretrained_checkpoint" if weights else model.weights.method,
        weights_sha256=weights.sha256 if weights else None,precision="FP16 storage; GPU FP32 accumulate; PIM FP16 lane accumulate",
        timing=timing,workload_checks=checks,operator_count_checks=workload,plan=plan,profiles=list(executor.profile.values()),
        hardware=hw.data,numpy_version=np.__version__,cross_mode_correctness="requires comparison script",
        boundary="prefill first input_length-1 tokens; decode includes last prompt token and subsequent output_length-1 generated tokens",
        paper_reproduction=False,measured_MI100_prediction_error=None,
        gpu_timing_status=hw.timing_status,
        ideal_scope=("runtime_gpu_dla_only_preserve_physical_transfers" if a.mode=="ideal" else None),
        unused_pim_omitted=a.mode=="gpu_only")
    if executor.capture is not None:
        executor.capture.save(out,spec)
        result["attention_capture"]="attention-capture.json"
    (out/"result.json").write_text(json.dumps(result,indent=2))
    backend.dump_stats()
    print("M1_RESULT",json.dumps(dict(simulated_seconds=timing["simulated_seconds"],
                                     data_kind=result["data_kind"],mode=a.mode)),flush=True)
