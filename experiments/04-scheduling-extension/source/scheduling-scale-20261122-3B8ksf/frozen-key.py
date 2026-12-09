"""Run exact attention scores with an immutable PIM key prefix and a GPU suffix."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from admission import Allocation, Hardware, HARDWARE, NAMES, Profile, ROOT, SPECS
from paise.model import KVCache, softmax
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


def load_helper(name, filename):
    path=Path(__file__).with_name(filename)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    # Module-level dataclasses resolve annotations via the loaded module name.
    helper=importlib.util.module_from_spec(spec)
    sys.modules[name]=helper
    spec.loader.exec_module(helper)
    return helper


full=load_helper("scale_full_gpt", "full-gpt.py")
projection=load_helper("scale_prefix_model", "prefix-model.py")


class FrozenKeyExecutor(full.CapacityExecutor):
    """Preserve the usual AS/softmax/AV interface and one AS call per layer."""

    AS=NAMES["AS"]

    def __init__(self,*args,prefix_tokens,**kwargs):
        super().__init__(*args,**kwargs)
        if prefix_tokens<=0 or self.feedback_rule!="static":
            raise ValueError("The immutable prefix uses only prepared PIM placement")
        self.prefix_tokens=prefix_tokens
        self.prefix_calls=0
        self._skip_mirror=False
        self._full_as_shape=None
        self.profiled_prefix_ticks=None

    def next_token(self,step,context):
        super().next_token(step,context)
        c=context+step
        tail=c-self.prefix_tokens
        active=True
        if self.profiled_prefix_ticks is not None:
            split=(1.02*self.profiled_prefix_ticks+
                   projection.gpu_scores(self.hw,self.spec,self.batch,tail).upper_ticks+
                   projection.join_scores(self.hw,self.spec,self.batch,c).upper_ticks)
            active=split<projection.gpu_scores(self.hw,self.spec,self.batch,c).upper_ticks
        for layer,row in self.resident.items():
            if row[self.AS]:
                self.plan[layer][self.AS]="pim" if active else "gpu"

    def is_pim(self,name,layer):
        return not (self._skip_mirror and name==self.AS) and super().is_pim(name,layer)

    def kv_update(self,layer,k,v,start,cache):
        if start<self.prefix_tokens and self.phase=="decode":
            raise ValueError("A live update cannot alter the immutable PIM prefix")
        self._skip_mirror=True
        try:
            return super().kv_update(layer,k,v,start,cache)
        finally:
            self._skip_mirror=False

    def note(self,name,layer,shape,**extra):
        if name==self.AS and self._full_as_shape is not None:
            shape=self._full_as_shape
        return super().note(name,layer,shape,**extra)

    def scores(self,layer,k,q):
        if not self.is_pim(self.AS,layer):
            return super().scores(layer,k,q)
        tail=k[:,:,self.prefix_tokens:]
        if tail.shape[2]<=0:
            raise ValueError("Decode must include the new GPU-resident key")
        self._full_as_shape=k.shape
        try:
            front=self._pim_attention(self.AS,layer,k[:,:,:self.prefix_tokens],q)
        finally:
            self._full_as_shape=None
        back=np.einsum("bhsd,bhtd->bhts",tail.astype(np.float32),q.astype(np.float32),
                       optimize=True).astype(np.float16)
        self.stats.gpu("as.suffix","gpu_compute",layer,
                       projection.gpu_scores(self.hw,self.spec,self.batch,tail.shape[2]))
        out=np.concatenate((front,back),axis=-1)
        self.stats.gpu("as.join","gpu_compute",layer,
                       projection.join_scores(self.hw,self.spec,self.batch,k.shape[2]))
        self.prefix_calls+=1
        return out


def smoke(model,batch,context,capacity,tokens,seed):
    from dataclasses import replace
    spec=replace(SPECS[model],layers=1)
    hw=Hardware(HARDWARE)
    if capacity<context or context+tokens-1<=capacity:
        raise ValueError("This smoke test must cross the compact capacity")
    config=json.loads(full.BASELINE.read_text())
    rng=np.random.default_rng(seed)
    backend=StudyBackend(hw,ROOT,full.LIBRARY)
    stats=Statistics(backend)
    try:
        layout=full.layout_for("AS",spec,hw,batch,capacity)
        p=Profile(capacity,layout.span_rows,1,1,1,1,1,1,1)
        placeholder=Profile(capacity,1,1,1,1,1,1,1,1)
        cache=KVCache(spec,batch,context+tokens-1)
        cache.length=context-1
        for x in (cache.k,cache.v):
            shape=x[...,:cache.length,:].shape
            x[...,:cache.length,:]=(rng.standard_normal(shape,dtype=np.float32)*.125).astype(np.float16)
        exe=FrozenKeyExecutor(spec,hw,backend,stats,"paise",batch,context-1,"as_av",cache.capacity,
                              frontend="atu_forward",output_path="active",atu_parameters=config["atu_parameters"],
                              verify_pim=True,prefix_tokens=context-1)
        with redirect_stdout(sys.stderr):
            exe.load_plan(Allocation((p,placeholder),(1,0)),cache,context)
        exe.profiled_prefix_ticks=10**15
        exe.next_token(0,context)
        if exe.is_pim(exe.AS,0):
            raise ValueError("An unfavorable prediction did not fall back to the GPU")
        exe.profiled_prefix_ticks=None
        original=full.digest(exe.layouts[0,exe.AS].image)
        prep_ticks=backend.now()
        max_error=0.
        rows=[]
        for step in range(tokens):
            exe.next_token(step,context)
            x=[(rng.standard_normal((batch,spec.heads,1,spec.head_dim),dtype=np.float32)*.125).astype(np.float16)
               for _ in range(3)]
            q,k,v=x
            position=cache.length
            ak,av=cache.write(0,k,v,position)
            begin=len(stats.events)
            tick=backend.now()
            exe.kv_update(0,k,v,position,cache)
            out=exe.scores(0,ak,q)
            reference=np.einsum("bhsd,bhtd->bhts",ak.astype(np.float32),q.astype(np.float32),
                                optimize=True)
            if out.shape!=reference.shape or not np.allclose(out,reference,atol=.004,rtol=.02):
                raise ValueError("Split AS changed the logical attention workload")
            max_error=max(max_error,float(np.max(np.abs(out.astype(np.float32)-reference))))
            scaled=(out.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16)
            prob=softmax(scaled,np.ones((1,1,1,ak.shape[2]),dtype=bool))
            result=exe.values(0,av,prob)
            if result.shape!=q.shape or not np.isfinite(result).all():
                raise ValueError("AV did not consume the combined softmax")
            events=stats.events[begin:]
            forbidden=[e for e in events if e["name"].startswith("kv.k.")]
            if forbidden:
                raise ValueError("The frozen prefix paid for a key mirror update")
            if sum(e["duration_ticks"] for e in events)!=backend.now()-tick:
                raise ValueError("The split timeline has unaccounted cycles")
            rows.append(dict(context=ak.shape[2],tail=ak.shape[2]-exe.prefix_tokens,
                             path_ticks=backend.now()-tick))
            cache.length+=1
        if full.digest(exe.layouts[0,exe.AS].image)!=original:
            raise ValueError("The physical key prefix changed")
        if (exe.prefix_calls!=tokens or exe.pim_reference_checks!=tokens
                or exe.calls!=[c for c in exe.calls if c["phase"]=="decode"]):
            raise ValueError("Wrong number of native PIM score calls")
        return dict(status="passed",model=model,batch=batch,context=context,capacity=capacity,
                    prefix_tokens=context-1,tokens=tokens,seed=seed,max_fp32_score_error=max_error,
                    numerical_pim_checks=exe.pim_reference_checks,setup_ticks=prep_ticks,
                    no_pim_kv_updates=True,rows=rows,tick_hz=hw.tick_hz)
    finally:
        backend.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=tuple(SPECS),required=True)
    parser.add_argument("--batch",type=int,required=True)
    parser.add_argument("--context",type=int,required=True)
    parser.add_argument("--capacity",type=int,required=True)
    parser.add_argument("--tokens",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    print(json.dumps(smoke(args.model,args.batch,args.context,args.capacity,args.tokens,args.seed),indent=2))


if __name__=="__main__":
    main()
