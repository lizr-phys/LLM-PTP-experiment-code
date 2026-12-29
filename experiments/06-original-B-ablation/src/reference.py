"""Create an independent 12-layer reference history. No measured placement information here."""
from scan import *
import hashlib, numpy as np
from paise.hardware import Hardware
from paise.model import SPECS,Transformer,KVCache,check_decode_workload
from paise.statistics import Statistics
from paise.experiment import PaiseExecutor
from paise.study_backend import StudyBackend
from paise.pretrained import GPT2Weights
from paise.active_study import ATTENTION,ActiveStudyExecutor
from paise.feedback_link_study import FeedbackLinkStudyExecutor,SharedReturnLane
from paise.scheduler import StaticScheduler
from paise.layout import Layout,ColumnSequentialLayout
O=T/'results/reproduction-active-output-20261117'
BASE=json.loads((O/'longer-plan.json').read_text())
HW=T/BASE['hardware']
LIB=T/'results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so'
spec=SPECS['gpt2_small']
def weights():
    z=GPT2Weights(T/BASE['weights_dir'])
    z.validate_spec(spec)
    return z
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def refname(b,c,seed):return Q/'results'/f'gpu-{b}-{c}-{seed}'
def ref(b,c,steps,seed):
    s=time.time()
    out=refname(b,c,seed)
    out.mkdir()
    assert c+steps-1<=1024
    h=Hardware(HW)
    backend=StudyBackend(h,T,None)
    stats=Statistics(backend)
    exe=PaiseExecutor(spec,h,backend,stats,'gpu_only',b,c,pim_kv_capacity=1024)
    w=weights()
    model=Transformer(spec,seed,exe,weights=w)
    cache=KVCache(spec,b,1024)
    prompt=np.random.default_rng(seed).integers(0,spec.vocab,(b,c),dtype=np.int64)
    exe.set_phase('prefill')
    model.forward(prompt[:,:-1],cache)
    assert cache.length==c-1
    stats.start=backend.now()
    print('prefix',c,stats.start,len(stats.events),time.time()-s,flush=True)
    np.savez(out/'prefix.npz',prompt=prompt,k=cache.k[...,:c-1,:],v=cache.v[...,:c-1,:])
    tok=prompt[:,-1:]
    seq=[]
    for t in range(steps):
        exe.set_phase('decode',t)
        z=model.forward(tok,cache)[:,-1,:]
        assert np.isfinite(z).all() and cache.length==c+t
        tok=np.argmax(z,axis=-1).astype(np.int64)[:,None]
        seq.append(tok[:,0].tolist())
    stats.end=backend.now()
    workload=check_decode_workload(exe.calls,spec,steps,c,b)
    tm=stats.finish(out)
    dump(out/'end.json',dict(b=b,c=c,seed=seed,steps=steps,prefix_ticks=stats.start,timing=tm,weights=w.sha256,
        tokens=seq,prefix_hash=sha(out/'prefix.npz'),hardware_sha=sha(HW),workload=workload,wall=time.time()-s))
    backend.close()
    print('reference OK',steps,time.time()-s)
if __name__=='__main__':ref(*map(int,sys.argv[1:]))
