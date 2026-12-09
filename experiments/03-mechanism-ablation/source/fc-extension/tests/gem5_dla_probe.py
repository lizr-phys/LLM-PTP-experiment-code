"""Two-token full-head GPT2/Llama attention probe; NOT a complete LLM run."""
import argparse,json,math,site,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from paise.hardware import Hardware
from paise.backend import Gem5Backend
from paise.statistics import Statistics
from paise.experiment import PaiseExecutor
from paise.layout import Layout,ColumnSequentialLayout
from paise.model import KVCache,SPECS

p=argparse.ArgumentParser()
p.add_argument("--hardware",required=True)
p.add_argument("--model",choices=list(SPECS),default="gpt2_small")
p.add_argument("--capacity",type=int)
p.add_argument("--disable-idle-skip",action="store_true")
p.add_argument("--idle-gap-ticks",type=int,default=0)
p.add_argument("--mode",choices=["gpu_only","paise","ideal"],required=True)
p.add_argument("--seed",type=int,default=7)
a=p.parse_args()
if a.capacity and a.capacity>=1024:
    import faulthandler
    faulthandler.dump_traceback_later(60,repeat=True,file=sys.stdout)
hw=Hardware(ROOT/a.hardware)
if hw.dla_model is None:raise ValueError("Trace hardware required")
backend=Gem5Backend(hw,ROOT,enable_pim=a.mode!="gpu_only")
backend.idle_skip=backend.idle_skip and not a.disable_idle_skip
stats=Statistics(backend)
base=SPECS[a.model];capacity=a.capacity or (4096 if a.model=="llama2_7b" else 64)
spec=SimpleNamespace(**(base.as_dict() | dict(layers=1,max_sequence=capacity)))
heads=spec.heads;dimension=spec.head_dim
executor=PaiseExecutor(spec,hw,backend,stats,a.mode,1,3,"as_av")
rng=np.random.default_rng(a.seed)
cache=KVCache(spec,1,capacity)
cache.k[0,:,:,:2,:]=rng.integers(-4,5,(1,heads,2,dimension)).astype(np.float16)/128
cache.v[0,:,:,:2,:]=rng.integers(-4,5,(1,heads,2,dimension)).astype(np.float16)/64
cache.length=2
layouts={"attention_scores":Layout(heads,capacity,dimension,hw.pim["channels"],4),
         "attention_values":ColumnSequentialLayout(heads,dimension,capacity,hw.pim["channels"],1)}
executor.layout_types={n:type(l) for n,l in layouts.items()}
executor.layout_specs={n:(l.matrices,l.rows,l.cols,l.channels,l.group) for n,l in layouts.items()}
executor.plan={0:{name:"pim" for name in layouts}} if a.mode!="gpu_only" else {}
if a.mode!="gpu_only":
    executor.initialize(None,cache)
executor.set_phase("decode")
stats.start=backend.now()
outputs=[];scores_padded=[];checks=[]
for step,position in enumerate([2,3]):
    executor.set_phase("decode",step)
    newk=rng.integers(-4,5,(1,heads,1,dimension)).astype(np.float16)/128
    newv=rng.integers(-4,5,(1,heads,1,dimension)).astype(np.float16)/64
    # Transformer.forward writes canonical KV before invoking the executor hook.
    cache.write(0,newk,newv,position)
    executor.kv_update(0,newk,newv,position,cache)
    if a.idle_gap_ticks:
        begin=backend.now()
        backend.elapse(a.idle_gap_ticks+step*17)
        stats.record("probe.exclusive_idle","sync",0,begin,backend.now())
    cache.length=position+1
    k=cache.k[0,:,:,:cache.length,:];v=cache.v[0,:,:,:cache.length,:]
    q=rng.integers(-4,5,(1,heads,1,dimension)).astype(np.float16)/16
    scores=executor.scores(0,k,q)
    reference_scores=np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),q.astype(np.float32)).astype(np.float16)
    as_error=float(np.max(np.abs(scores.astype(np.float32)-reference_scores.astype(np.float32))))
    z=scores.astype(np.float32)/math.sqrt(dimension);z-=z.max(axis=-1,keepdims=True)
    probability=np.exp(z);probability=(probability/probability.sum(axis=-1,keepdims=True)).astype(np.float16)
    executor.gpu_op("attention_scale",0,scores)
    executor.gpu_op("softmax",0,probability)
    output=executor.values(0,v,probability)
    ref=np.einsum("bhts,bhsd->bhtd",probability.astype(np.float32),v.astype(np.float32)).astype(np.float16)
    av_error=float(np.max(np.abs(output.astype(np.float32)-ref.astype(np.float32))))
    if as_error>0.001 or av_error>0.001 or not np.count_nonzero(output):
        debug=Path(__import__("m5").options.outdir).parent
        extra={}
        if a.mode!="gpu_only":
            kl=executor.layouts[0,"attention_scores"]
            vl=executor.layouts[0,"attention_values"]
            qq=q[:,:,0,:].reshape(heads,dimension)
            extra=dict(layout_k=kl.unpack(),layout_v=vl.unpack(),
                       input_expected=kl.inputs(qq),input_trace=executor.dla_inputs(kl,qq))
        np.savez(debug/"failure-numerical.npz",scores=scores,reference_scores=reference_scores,
                 output=output,reference_output=ref,k=k,v=v,q=q,**extra)
        print("FAILED_SCORES",scores.ravel()[:12],reference_scores.ravel()[:12],flush=True)
        raise RuntimeError(f"Nonzero attention mismatch: AS={as_error},AV={av_error}")
    padded=np.zeros((1,heads,1,capacity),np.float16);padded[...,:cache.length]=scores
    scores_padded.append(padded);outputs.append(output.copy())
    checks.append(dict(token=step,cache_length=cache.length,as_error=as_error,av_error=av_error,
                       nonzero_output=int(np.count_nonzero(output))))
    print("GPU_TRACE_ATTENTION_TOKEN",step,backend.now(),as_error,av_error,flush=True)
stats.end=backend.now()
out=Path(__import__("m5").options.outdir).parent
timing=stats.finish(out)
np.savez(out/"numerical.npz",output=np.stack(outputs),scores=np.stack(scores_padded),
         k=cache.k[...,:cache.length,:],v=cache.v[...,:cache.length,:])
if a.mode!="gpu_only":
    if not any(e["name"]=="kv.v.rmw_read" and e["read_bytes"]>0 for e in stats.events):
        raise RuntimeError("V masked read-modify-write path did not execute")
    if not any(e.get("gpu_trace_json") for e in stats.events):
        raise RuntimeError("Trace metadata missing from actual PAISE intervals")
result=dict(passed=True,mode=a.mode,hardware=hw.data,timing=timing,checks=checks,seed=a.seed,
    heads=heads,head_dim=dimension,tokens=2,capacity=capacity,model=a.model,scope="one attention block, two updates; not full model decoding",
    gpu_timing_status=hw.timing_status,native_gfx9_isa=False,full_model_decoding_verified=False,
    ideal_scope="Runtime DLA duration removed, numerical transforms and physical PIM RMW retained")
(out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
backend.dump_stats()
print("GPU_TRACE_ATTENTION_RESULT",json.dumps({"passed":True,"mode":a.mode,"simulated_ticks":timing["simulated_ticks"]}),flush=True)
