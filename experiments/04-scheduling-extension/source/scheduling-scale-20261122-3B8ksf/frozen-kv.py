"""Exact prefix/suffix placement for both attention scores and value aggregation."""
import argparse
from collections import Counter
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from admission import Allocation, HARDWARE, Hardware, NAMES, Profile, ROOT, SPECS, layout_for
from paise.model import KVCache, softmax
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


def helper(name, filename):
    path=Path(__file__).with_name(filename)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Required source is unavailable: {path}")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


full=helper("native_prefix_full", "full-gpt.py")
cost=helper("native_prefix_cost", "prefix-model.py")


def av_tail(hw, spec, batch, length):
    heads=batch*spec.heads
    cells=heads*length*spec.head_dim
    out=heads*spec.head_dim
    # Keep the new-token partials in FP32 until after merging with PIM.
    return hw.cost(2*(cells+heads*length),4*out,3*cells,(out+3)//4)


def av_join(hw, spec, batch):
    words=batch*spec.hidden
    return hw.cost(6*words,2*words,2*words,(words+255)//256)


class FrozenKVExecutor(full.CapacityExecutor):
    """Route old inputs to PIM, while computing the exact growing tail on GPU."""

    def __init__(self,*args,prefix_tokens,read_only,prefix_profile=None,**kwargs):
        super().__init__(*args,**kwargs)
        if prefix_tokens<=0 or self.feedback_rule!="static":
            raise ValueError("Need a prepared static layout and nonempty prefix")
        self.prefix_tokens=prefix_tokens
        self.read_only=frozenset(read_only)
        self.forecast=prefix_profile
        self.split_counts=Counter()
        self.skip_mirror=False
        self.logical_shape=None

    def next_token(self,step,context):
        super().next_token(step,context)
        live=context+step
        tail=live-self.prefix_tokens
        if tail<1:
            raise ValueError("No suffix in a decode token")
        for name in self.read_only:
            op="AS" if name==NAMES["AS"] else "AV"
            active=True
            if self.forecast is not None:
                p=self.forecast[name]
                if op=="AS":
                    g=cost.gpu_scores(self.hw,self.spec,self.batch,live)
                    separate=cost.gpu_scores(self.hw,self.spec,self.batch,tail).upper_ticks
                    separate+=cost.join_scores(self.hw,self.spec,self.batch,live).upper_ticks
                else:
                    g=cost.gpu_values(self.hw,self.spec,self.batch,live)
                    separate=av_tail(self.hw,self.spec,self.batch,tail).upper_ticks
                    separate+=av_join(self.hw,self.spec,self.batch).upper_ticks
                active=1.02*p+separate<g.upper_ticks
            for layer,resident in self.resident.items():
                if resident[name]:
                    self.plan[layer][name]="pim" if active else "gpu"

    def is_pim(self,name,layer):
        return not (self.skip_mirror and name in self.read_only) and super().is_pim(name,layer)

    def kv_update(self,layer,k,v,start,cache):
        if start<self.prefix_tokens:
            raise ValueError("A decode write would invalidate the immutable prefix")
        self.skip_mirror=True
        try:
            return super().kv_update(layer,k,v,start,cache)
        finally:
            self.skip_mirror=False

    def note(self,name,layer,shape,**extra):
        if self.logical_shape is not None and self.logical_shape[0]==name:
            shape=self.logical_shape[1]
        return super().note(name,layer,shape,**extra)

    def prefix(self,name,layer,whole,operand):
        self.logical_shape=(name,whole.shape)
        try:
            return self._pim_attention(name,layer,whole[:,:,:self.prefix_tokens],operand)
        finally:
            self.logical_shape=None

    def scores(self,layer,keys,query):
        name=NAMES["AS"]
        if name not in self.read_only or not self.is_pim(name,layer):
            return super().scores(layer,keys,query)
        p=self.prefix_tokens
        first=self.prefix(name,layer,keys,query)
        tail=keys[:,:,p:]
        rest=np.einsum("bhsd,bhtd->bhts",tail.astype(np.float32),query.astype(np.float32),
                       optimize=True).astype(np.float16)
        self.stats.gpu("as.suffix","gpu_compute",layer,
                       cost.gpu_scores(self.hw,self.spec,self.batch,tail.shape[2]))
        result=np.concatenate((first,rest),axis=-1)
        self.stats.gpu("as.join","gpu_compute",layer,
                       cost.join_scores(self.hw,self.spec,self.batch,keys.shape[2]))
        self.split_counts["AS"]+=1
        return result

    def values(self,layer,values,prob):
        name=NAMES["AV"]
        if name not in self.read_only or not self.is_pim(name,layer):
            return super().values(layer,values,prob)
        p=self.prefix_tokens
        first=self.prefix(name,layer,values,prob[:,:,:,:p])
        tail=values[:,:,p:]
        rest=np.einsum("bhts,bhsd->bhtd",prob[:,:,:,p:].astype(np.float32),tail.astype(np.float32),
                       optimize=True)
        self.stats.gpu("av.suffix","gpu_compute",layer,av_tail(self.hw,self.spec,self.batch,tail.shape[2]))
        result=(first.astype(np.float32)+rest).astype(np.float16)
        self.stats.gpu("av.join","gpu_compute",layer,av_join(self.hw,self.spec,self.batch))
        self.split_counts["AV"]+=1
        return result


def run(model,batch,context,capacity,tails,seed):
    spec=replace(SPECS[model],layers=1)
    hw=Hardware(HARDWARE)
    prefix=context-1
    maximum=prefix+max(tails)
    if capacity<prefix or maximum>spec.max_sequence or min(tails)<=0:
        raise ValueError("Invalid prefix or tail length")
    params=json.loads(full.BASELINE.read_text())["atu_parameters"]
    rng=np.random.default_rng(seed)
    shape=(1,batch,spec.heads,maximum,spec.head_dim)
    arrays=[(rng.standard_normal(shape,dtype=np.float32)*.125).astype(np.float16) for _ in range(2)]
    backend=StudyBackend(hw,ROOT,full.LIBRARY)
    stats=Statistics(backend)
    cache=KVCache(spec,batch,maximum)
    try:
        cache.length=prefix
        for target,source in zip((cache.k,cache.v),arrays,strict=True):
            target[...,:prefix,:]=source[...,:prefix,:]
        slices=[]
        for op in NAMES:
            rows=layout_for(op,spec,hw,batch,capacity).span_rows
            slices.append(Profile(capacity,rows,1,1,1,1,1,1,1))
        exe=FrozenKVExecutor(spec,hw,backend,stats,"paise",batch,context-1,"as_av",maximum,
                           frontend="atu_forward",output_path="active",atu_parameters=params,
                           verify_pim=True,prefix_tokens=prefix,read_only=NAMES.values())
        exe.load_plan(Allocation(tuple(slices),(1,1)),cache,context)
        cold=backend.now()
        old_images={n:full.digest(l.image) for n,l in exe.layouts.items()}
        rows=[]
        for t in tails:
            live=prefix+t
            step=live-context
            # The probe starts from a supplied complete logical suffix and
            # appends one final key/value on the real route under test.
            cache.length=live-1
            for target,source in zip((cache.k,cache.v),arrays,strict=True):
                target[...,prefix:live-1,:]=source[...,prefix:live-1,:]
            key,val=(x[0,:,:,live-1:live] for x in arrays)
            pastk,pastv=cache.write(0,key,val,live-1)
            query=(rng.standard_normal(key.shape,dtype=np.float32)*.125).astype(np.float16)
            exe.next_token(step,context)
            stats.events.clear()
            begin=backend.now()
            exe.kv_update(0,key,val,live-1,cache)
            scored=exe.scores(0,pastk,query)
            a=np.einsum("bhsd,bhtd->bhts",pastk.astype(np.float32),query.astype(np.float32),optimize=True)
            if not np.allclose(scored,a,atol=.004,rtol=.02):
                raise ValueError(f"Split AS precision fails at context {live}")
            p=softmax((scored.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                      np.ones((1,1,1,live),dtype=bool))
            if not np.allclose(p.sum(-1,dtype=np.float32),1.,atol=.002):
                raise ValueError("The global softmax did not normalize all positions")
            value=exe.values(0,pastv,p)
            reference=np.einsum("bhts,bhsd->bhtd",p.astype(np.float32),pastv.astype(np.float32),optimize=True)
            if not np.allclose(value,reference,atol=.004,rtol=.02):
                raise ValueError(f"Split value aggregation fails at context {live}")
            totals=Counter()
            base=0
            end=begin
            for e in stats.events:
                if e["name"].startswith(("kv.k.","kv.v.")):
                    raise ValueError("The frozen mirror was written")
                if end!=e["start_tick"]:
                    raise ValueError("Gap in the serial path")
                totals[e["category"]]+=e["duration_ticks"]
                end=e["end_tick"]
                if e["name"]=="kv.canonical":
                    base+=e["duration_ticks"]
            if end!=backend.now() or sum(totals.values())!=end-begin:
                raise ValueError("Timeline does not close")
            g1=cost.gpu_scores(hw,spec,batch,live).upper_ticks
            g2=cost.gpu_values(hw,spec,batch,live).upper_ticks
            rows.append(dict(tail=t,context=live,canonical_kv_ticks=base,serial_split_ticks=end-begin,
                             full_gpu_attention_ticks=base+g1+g2,
                             as_max_error=float(np.max(np.abs(scored.astype(np.float32)-a))),
                             av_max_error=float(np.max(np.abs(value.astype(np.float32)-reference))),
                             split_parts=dict(totals)))
        if old_images!={n:full.digest(l.image) for n,l in exe.layouts.items()}:
            raise ValueError("Resident prefix bytes changed")
        if exe.pim_reference_checks!=2*len(tails):
            raise ValueError("Missing native PIM numerical comparison")
        return dict(status="passed",model=model,seed=seed,batch=batch,initial_context=context,
                    capacity=capacity,read_only_prefix=prefix,pim_checks=exe.pim_reference_checks,
                    initialization_ticks=cold,tick_hz=hw.tick_hz,rows=rows,
                    timing_scope="One representative layer. Actual native PIM, GPU architectural; "
                                 "complete single AS/AV plus canonical KV, softmax cost shared and excluded")
    finally:
        backend.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",choices=tuple(SPECS),required=True)
    ap.add_argument("--batch",type=int,required=True)
    ap.add_argument("--context",type=int,required=True)
    ap.add_argument("--capacity",type=int,required=True)
    ap.add_argument("--tails",type=int,nargs="+",required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    result=run(args.model,args.batch,args.context,args.capacity,args.tails,args.seed)
    with args.output.open("x") as output:
        output.write(json.dumps(result,indent=2)+"\n")
    print(f"Passed {args.model} B{args.batch}, {result['pim_checks']} numerical PIM checks",flush=True)


if __name__=="__main__":
    main()
