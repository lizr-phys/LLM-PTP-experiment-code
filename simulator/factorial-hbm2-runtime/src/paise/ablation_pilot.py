"""Exploratory full-model A/B resource simulation; C is deliberately gated off.

PIM arithmetic uses the existing independent logical FP16 reference. Service
durations use a frozen historical lookup, NOT a live PIMSimulator in this run.
"""
import argparse, csv, hashlib, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from .experiment import PaiseExecutor
from .model import SPECS, Transformer, KVCache, FunctionalExecutor, check_decode_workload
from .pretrained import GPT2Weights
from .layout import Layout, ColumnSequentialLayout
from .hardware import Hardware, Cost
from .statistics import Statistics
from .r2c2_feedback import EMAFeedback
from .dla_trace import DlaModel

NAMES = ("attention_scores", "attention_values")
PREFIX = {"attention_scores":"as", "attention_values":"av"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2)+"\n")


class ResourceClock:
    """An explicit SERIAL resource timeline, never a gem5/measured device clock."""
    def __init__(self, hardware):
        self.hw=hardware
        self.tick=0
    def now(self): return self.tick
    def elapse(self,ticks):
        ticks=int(ticks)
        if ticks<0: raise ValueError("negative modeled service")
        self.tick+=ticks


class AtuIngress:
    def __init__(self, hardware, assumptions):
        self.hw=hardware
        self.p=assumptions
        self.work=Counter()
        self.cycle_ticks=hardware.tick_hz//hardware.gpu_hz

    def footprint(self, layouts, layers):
        data_bytes=layers*sum(l.physical_bytes for l in layouts.values())
        entries=layers*sum(math.ceil(l.physical_bytes/self.p["management_granularity_bytes"])
                           for l in layouts.values())
        tables=entries*self.p["mapping_entry_bytes"]*self.p["table_copies_reserved"]
        total=tables+self.p["streaming_buffer_bytes"]
        if total>self.p["sram_budget_bytes"]:raise ValueError("ATU SRAM capacity exceeded")
        return dict(resident_physical_bytes=data_bytes,mapping_entries=entries,
                    reserved_table_bytes=tables,streaming_buffer_bytes=self.p["streaming_buffer_bytes"],
                    accounted_sram_bytes=total,budget_bytes=self.p["sram_budget_bytes"],
                    other_control_metadata="not implemented; reserve remaining SRAM margin")

    def cost(self, source_bytes, clear_bytes, scatter_lanes, metadata_bytes, lookups):
        p=self.p
        # Explicit zero-fill lane work and local-buffer writes; no free padding.
        lanes=clear_bytes//2+scatter_lanes
        local_bytes=clear_bytes+scatter_lanes*2+metadata_bytes
        cycles=(math.ceil(lookups/p["lookup_ports"])*p["lookup_latency_cycles"]
                +math.ceil(lanes/p["routed_fp16_lanes_per_cycle"])
                +math.ceil(local_bytes/p["local_buffer_bytes_per_cycle"])
                +self.hw.gpu["descriptor_words"]*self.hw.gpu["descriptor_word_cycles"])
        source_ticks=math.ceil(source_bytes/(self.hw.gpu["memory_bandwidth_GBs"]*1e9)*self.hw.tick_hz)
        ticks=int(cycles*self.cycle_ticks+source_ticks)
        self.work.update(source_read_bytes=source_bytes,zero_bytes=clear_bytes,
            routed_fp16_lanes=scatter_lanes,local_buffer_bytes=local_bytes,lookup_count=lookups,
            modeled_ticks=ticks)
        return Cost(source_bytes,local_bytes,lanes,int(cycles*self.cycle_ticks),
                    source_ticks,0,ticks,ticks)

    def input_cost(self, layout, active_cols):
        clear=layout.physical_rows//64*layout.physical_cols*2
        routed=layout.matrices*layout.channels_per_group*active_cols
        return self.cost(layout.matrices*active_cols*2,clear,routed,0,
                         math.ceil(clear/self.p["management_granularity_bytes"]))

    def update_cost(self, layout, words, values):
        grain_words=self.p["management_granularity_bytes"]//32
        lookups=len({int(word)//grain_words for word in words})
        return self.cost(values.nbytes,len(words)*32,values.size,len(words)*10,lookups)


class PilotExecutor(PaiseExecutor):
    def __init__(self,spec,hw,stats,plan,arm,batch,service,reference_class):
        clock=stats.backend
        super().__init__(spec,hw,clock,stats,"paise",batch,plan["input_length"],"as_av",plan["pim_kv_capacity"])
        if arm.get("C"):raise ValueError("C target policy has not been authorized for this pilot")
        self.contract=plan;self.arm=arm;self.service=service
        self.atu=AtuIngress(hw,plan["A_assumptions"])
        self.layouts={}
        self.feedback={(l,n):EMAFeedback(plan["B_assumptions"]["smoothing"],
                                         plan["B_assumptions"]["window"])
                       for l in range(spec.layers) for n in NAMES}
        self.oracle=reference_class();self.oracle.phase="decode"
        self.decisions=[];self.checks=Counter();self.prediction_cache={}
        self.frozen_choices={}
        self.footprint=None

    def emit(self,name,category,layer,ticks,**extra):
        start=self.backend.now();self.backend.elapse(ticks)
        return self.stats.record(name,category,layer,start,self.backend.now(),model_source=
            "architectural_GPU_SIMT_or_historical_PIM_resource_lookup",**extra)

    def component(self,name,bytes_count=None,direction=None):
        entry=self.service["components"][name]
        if bytes_count is not None and bytes_count:
            if sorted(entry[direction+"_bytes"]) != [bytes_count]:
                raise ValueError("historical traffic shape differs: "+name)
        if not entry["samples"] and bytes_count:
            raise ValueError("missing service is NOT zero cost: "+name)
        return int(entry["ticks_max"])

    def gpu_attention_cost(self,name,context,query_tokens=1):
        m=self.batch*self.spec.heads;d=self.spec.head_dim;s=context;t=query_tokens
        if name==NAMES[0]:
            return self.hw.cost(m*(s*d+t*d)*2,m*t*s*2,3*m*t*s*d,math.ceil(m*t*s/4))
        return self.hw.cost(m*(s*d+t*s)*2,m*t*d*2,3*m*t*s*d,math.ceil(m*t*d/4))

    def prepare_transforms(self,name,context):
        key=(name,context)
        if key not in self.prediction_cache:
            layout=self.layouts[(0,name)]
            active_cols=self.spec.head_dim if name==NAMES[0] else context
            source=layout.matrices*active_cols*2
            # Both paths retain the complete fused output-reduction cost.
            before=Counter(self.atu.work)
            inp=(self.atu.input_cost(layout,active_cols) if self.arm["A"] else
                 self.estimate_transform(layout,source,"input"))
            # Predicting a cost must not add executed work counters.
            self.atu.work=before
            rows=context if name==NAMES[0] else None
            output=self.estimate_transform(layout,0,"output",rows)
            prefix=PREFIX[name]
            service=sum(self.component(prefix+suffix) for suffix in (".kernel",".readback",".wait"))
            self.prediction_cache[key]=(inp,output,service)
        return self.prediction_cache[key]

    def choose(self,layer,name,context):
        inp,out,service=self.prepare_transforms(name,context)
        predicted=inp.upper_ticks+out.upper_ticks+service
        gpu=self.gpu_attention_cost(name,context).upper_ticks
        state=self.feedback[(layer,name)]
        if self.arm["B"]:
            resource="pim" if state.eta*predicted<gpu else "gpu"
        else:
            resource=self.frozen_choices[(name,context)]
        # Positive, declared control-resource cost in both arms; no free scheduler.
        control=self.hw.cost(32,8,8,1,descriptor=False)
        self.stats.gpu(name+".decision","scheduler",layer,control)
        return resource,predicted,gpu,state.eta

    def initialize_pilot(self,cache):
        self.set_phase("initialization")
        geometry=self.geometry()
        self.footprint=self.atu.footprint({n:geometry[n] for n in NAMES},self.spec.layers)
        for layer in range(self.spec.layers):
            for name in NAMES:
                layout=type(geometry[name])(geometry[name].matrices,geometry[name].rows,
                    geometry[name].cols,geometry[name].channels,geometry[name].group)
                values=np.zeros((layout.matrices,layout.rows,layout.cols),np.float16)
                if name==NAMES[0]:
                    values[:,:cache.length]=cache.k[layer,:,:,:cache.length,:].reshape(
                        layout.matrices,cache.length,self.spec.head_dim)
                else:
                    values[:,:,:cache.length]=cache.v[layer,:,:,:cache.length,:].reshape(
                        layout.matrices,cache.length,self.spec.head_dim).transpose(0,2,1)
                layout.pack(values)
                self.layouts[(layer,name)]=layout
                if self.arm["A"]:
                    active=cache.length*self.batch*self.spec.heads*self.spec.head_dim
                    cost=self.atu.cost(active*2,layout.physical_bytes,active,0,
                        math.ceil(layout.physical_bytes/self.atu.p["management_granularity_bytes"]))
                    self.stats.gpu(name+".initial_atu","atu",layer,cost)
                else:
                    ticks=self.service["initialization"][name+".initial_dla"]["ticks_max"]
                    if ticks<=0:raise ValueError("missing initial DLA reference")
                    self.emit(name+".initial_dla","dla",layer,ticks)
                for suffix,category in ((".initial_store.load","transfer"),(".initial_store.wait","sync")):
                    ticks=self.service["initialization"][name+suffix]["ticks_max"]
                    self.emit(name+suffix,category,layer,ticks)
        if self.arm["A"]:
            entries=self.footprint["mapping_entries"]
            ticks=(entries*self.hw.pim["cycle_ticks"]+
                   math.ceil(entries*self.atu.p["mapping_entry_bytes"]/
                       (self.hw.gpu["gpu_pim_bandwidth_GBs"]*1e9)*self.hw.tick_hz))
            self.emit("atu.table_initialize","atu",0,ticks,entries=entries)
        # Freeze a model-based schedule BEFORE decode; uses no future observations.
        for context in range(self.contract["input_length"],
                             self.contract["input_length"]+self.contract["output_length"]):
            for name in NAMES:
                inp,out,service=self.prepare_transforms(name,context)
                predicted=inp.upper_ticks+out.upper_ticks+service
                self.frozen_choices[(name,context)]="pim" if predicted<self.gpu_attention_cost(name,context).upper_ticks else "gpu"
        self.initialized=True

    def kv_update(self,layer,k,v,start,cache):
        FunctionalExecutor.kv_update(self,layer,k,v,start,cache)
        self.stats.gpu("kv.canonical","kv_update",layer,self.hw.cost(
            k.nbytes+v.nbytes,k.nbytes+v.nbytes,k.size+v.size,math.ceil((k.size+v.size)/256)))
        if self.phase!="decode":return
        # Identical always-current PIM mirrors, independent of chosen device.
        for name,kind,values in ((NAMES[0],"k",k[:,:,0,:].reshape(-1,self.spec.head_dim)),
                                 (NAMES[1],"v",v[:,:,0,:].reshape(-1,self.spec.head_dim))):
            layout=self.layouts[(layer,name)]
            old=layout.image.copy().view(np.uint16).reshape(-1,16)
            if self.arm["A"]:
                words,masks,payload=(layout.k_update(start,values) if kind=="k" else layout.v_update(start,values))
                prep=self.atu.update_cost(layout,words,values)
                merge=self.hw.trace_cost(self.hw.dla_model.merge(masks))
            else:
                words,masks,payload,prep,merge=self.dla_update(layout,start,values,kind)
            expected=DlaModel.apply_merge(old[np.asarray(words)],masks,payload)
            actual=layout.image.view(np.uint16).reshape(-1,16)[np.asarray(words)]
            if not np.array_equal(expected,actual):raise ValueError("masked KV update corrupted a lane")
            logical=layout.unpack()
            want=(cache.k[layer,:,:,:start+1,:].reshape(layout.matrices,start+1,self.spec.head_dim)
                  if kind=="k" else cache.v[layer,:,:,:start+1,:].reshape(
                      layout.matrices,start+1,self.spec.head_dim).transpose(0,2,1))
            valid=logical[:,:start+1,:] if kind=="k" else logical[:,:,:start+1]
            if not np.array_equal(valid.view(np.uint16),want.view(np.uint16)):
                raise ValueError("physical KV mirror differs from canonical cache")
            self.checks["kv_masked_and_logical"]+=1
            self.stats.gpu("kv."+kind+".index","atu" if self.arm["A"] else "dla",layer,prep)
            partial=sum(mask!=65535 for mask in masks)
            if partial:
                ticks=self.component("kv."+kind+".rmw_read",partial*32,"read")
                self.emit("kv."+kind+".rmw_read","transfer",layer,ticks,read_bytes=partial*32)
                self.stats.gpu("kv."+kind+".merge","fused_merge",layer,merge)
            ticks=self.component("kv."+kind+".write",len(words)*32,"write")
            self.emit("kv."+kind+".write","transfer",layer,ticks,write_bytes=len(words)*32)
            self.emit("kv."+kind+".wait","sync",layer,self.component("kv."+kind+".wait"))

    def attention(self,name,layer,tensor,query):
        context=tensor.shape[2]
        if self.phase!="decode":
            got=(FunctionalExecutor.scores(self,layer,tensor,query) if name==NAMES[0]
                 else FunctionalExecutor.values(self,layer,tensor,query))
            self.stats.gpu(name,"gpu_compute",layer,self.gpu_attention_cost(name,context,query.shape[2]))
            return got
        resource,predicted,gpu,eta=self.choose(layer,name,context)
        if resource=="gpu":
            got=(FunctionalExecutor.scores(self,layer,tensor,query) if name==NAMES[0]
                 else FunctionalExecutor.values(self,layer,tensor,query))
            self.stats.gpu(name,"gpu_compute",layer,self.gpu_attention_cost(name,context))
            actual=gpu
            self.checks["gpu_functional"]+=1
        else:
            self.note(name,layer,tensor.shape)
            layout=self.layouts[(layer,name)]
            # Actual buffer construction remains necessary for either adaptation path.
            vectors=(query[:,:,0,:].reshape(layout.matrices,self.spec.head_dim) if name==NAMES[0] else
                     np.pad(query[:,:,0,:].reshape(layout.matrices,context),((0,0),(0,self.kv_capacity-context))))
            inputs=layout.inputs(vectors)
            if name==NAMES[0]:
                got=self.oracle.scores(layer,tensor,query)
            else:
                got=self.oracle.values(layer,tensor,query)
            if not np.isfinite(got).all():raise ValueError("nonfinite logical PIM result")
            inp,output,service=self.prepare_transforms(name,context)
            if self.arm["A"]:
                inp=self.atu.input_cost(layout,self.spec.head_dim if name==NAMES[0] else context)
            self.stats.gpu(PREFIX[name]+".input","atu" if self.arm["A"] else "dla",layer,inp)
            prefix=PREFIX[name]
            for suffix,category in ((".wait","sync"),(".kernel","pim_compute"),(".readback","transfer")):
                self.emit(prefix+suffix,category,layer,self.component(prefix+suffix),
                          resource_model=True)
            self.stats.gpu(prefix+".output","fused_output",layer,output)
            actual=inp.upper_ticks+output.upper_ticks+service
            self.checks["logical_pim_arithmetic"]+=1
            self.checks["constructed_input_buffers"]+=1
        state=self.feedback[(layer,name)]
        if self.arm["B"] and resource=="pim":
            state.observe(actual,predicted)
            n=self.contract["B_assumptions"]["window"]
            self.stats.gpu(name+".feedback","scheduler",layer,
                           self.hw.cost((n+2)*8,24,n+12,1,descriptor=False))
        self.decisions.append(dict(token=self.token,layer=layer,operator=name,context=context,
            resource=resource,predicted_pim_ticks=predicted,gpu_ticks=gpu,actual_ticks=actual,
            eta_before=eta,eta_after=state.eta,observations=state.observations,updates=state.updates))
        return got

    def scores(self,layer,k,q):return self.attention(NAMES[0],layer,k,q)
    def values(self,layer,v,prob):return self.attention(NAMES[1],layer,v,prob)


def main(argv=None):
    from replay_pim_fp16 import PIMArithmeticReference
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",required=True);parser.add_argument("--arm",required=True)
    parser.add_argument("--batch",type=int,required=True);parser.add_argument("--output",required=True)
    a=parser.parse_args(argv);root=Path(__file__).resolve().parents[2];study=Path(a.study)
    plan=json.loads((study/"plan.json").read_text())
    arm=next(row for row in plan["arms"] if row["id"]==a.arm)
    if a.batch not in plan["batches"]:raise ValueError("undeclared batch")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    hw=Hardware(root/plan["hardware"])
    service=json.loads(Path(plan["service_model"]["path"]).read_text())[str(a.batch)]
    if digest(Path(plan["service_model"]["path"]))!=plan["service_model"]["sha256"]:
        raise ValueError("frozen PIM service source changed")
    clock=ResourceClock(hw);stats=Statistics(clock)
    ex=PilotExecutor(SPECS[plan["model"]],hw,stats,plan,arm,a.batch,service,PIMArithmeticReference)
    weights=GPT2Weights(root/plan["weights_dir"])
    model=Transformer(SPECS[plan["model"]],plan["seed"],ex,weights=weights)
    prompt=np.random.default_rng(plan["seed"]).integers(0,model.spec.vocab,
        (a.batch,plan["input_length"]),dtype=np.int64)
    cache=KVCache(model.spec,a.batch,plan["pim_kv_capacity"])
    ex.set_phase("prefill");model.forward(prompt[:,:-1],cache)
    prefill_ticks=clock.now()
    ex.initialize_pilot(cache);initialization_ticks=clock.now()-prefill_ticks
    ex.set_phase("decode");stats.start=clock.now()
    token=prompt[:,-1:];tokens=[];logits=[];hidden=[]
    for step in range(plan["output_length"]):
        ex.set_phase("decode",step)
        z=model.forward(token,cache)[:,-1,:]
        if cache.length!=plan["input_length"]+step:raise ValueError("KV growth mismatch")
        token=np.argmax(z,axis=-1).astype(np.int64)[:,None]
        tokens.append(token[:,0].copy());logits.append(z.copy());hidden.append(model.last_hidden[:,0,:].copy())
        print("ABLATION_PILOT",a.arm,a.batch,step,clock.now(),flush=True)
    stats.end=clock.now()
    workload=check_decode_workload(ex.calls,model.spec,plan["output_length"],plan["input_length"],a.batch)
    timing=stats.finish(out)
    with (out/"decisions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(ex.decisions[0]));writer.writeheader();writer.writerows(ex.decisions)
    np.savez(out/"numerical.npz",prompt=prompt,tokens=np.stack(tokens),logits=np.stack(logits),
        hidden=np.stack(hidden),k=cache.k[...,:cache.length,:],v=cache.v[...,:cache.length,:])
    result=dict(status="completed_resource_model_pilot",scope=plan["scope"],arm=arm,
        model=model.spec.as_dict(),batch=a.batch,input_length=plan["input_length"],
        output_length=plan["output_length"],seed=plan["seed"],pim_kv_capacity=plan["pim_kv_capacity"],
        weights_sha256=weights.sha256,precision=plan["precision"],hardware=hw.data,
        timing=timing,prefill_ticks=prefill_ticks,initialization_ticks=initialization_ticks,
        checks=dict(ex.checks),workload=workload,atu_work=dict(ex.atu.work),atu_footprint=ex.footprint,
        decisions=Counter(row["resource"] for row in ex.decisions),
        feedback_updates=sum(state.updates for state in ex.feedback.values()),
        numerical_sha256=digest(out/"numerical.npz"),plan_sha256=digest(study/"plan.json"),
        new_live_PIM_execution=False,full_AR_functional_graph=True,physical_C_remap=False,
        C_status=plan["C_status"],formal_four_arm_completed=False,wall_seconds=time.monotonic()-start,
        source_sha256={p:digest(root/p) for p in ("src/paise/ablation_pilot.py",
            "src/paise/model.py","src/paise/layout.py","src/paise/dla_trace.py",
            "src/paise/hardware.py","tests/replay_pim_fp16.py")})
    write_json(out/"result.json",result)
    print("PILOT_COMPLETED",timing["simulated_seconds"],dict(ex.checks),flush=True)


if __name__=="__main__":main()

