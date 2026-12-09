"""Full GPT-2 geometry: cached decoding vs independent full-context recomputation."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paise.model import Transformer,KVCache,SPECS,check_decode_workload

spec=SPECS["gpt2_small"]
import argparse
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=7)
seed=p.parse_args().seed
cached=Transformer(spec,seed)
reference=Transformer(spec,seed)
# Same deterministic weights; reference recomputes every context without past state.
context=np.array([[23,170,42]],dtype=np.int64)
cache=KVCache(spec,1,8)
cached.forward(context[:,:-1],cache)
checks=[]
for step in range(2):
    cached.exec.phase="decode";cached.exec.token=step
    got=cached.forward(context[:,-1:],cache)[:,-1,:]
    fresh=KVCache(spec,1,8)
    ref=reference.forward(context,fresh)[:,-1,:]
    err=float(np.max(np.abs(got.astype(np.float32)-ref.astype(np.float32))))
    kv_error=float(np.max(np.abs(cache.k[...,:cache.length,:].astype(np.float32)-
                                  fresh.k[...,:fresh.length,:].astype(np.float32))))
    v_error=float(np.max(np.abs(cache.v[...,:cache.length,:].astype(np.float32)-
                                 fresh.v[...,:fresh.length,:].astype(np.float32))))
    same=bool(np.array_equal(np.argmax(got,axis=-1),np.argmax(ref,axis=-1)))
    # FP16 quantization can differ by a final bit across BLAS GEMM/GEMV order.
    assert err<=0.02 and kv_error<=0.01 and v_error<=0.01 and same,(err,kv_error,same)
    checks.append(dict(step=step,cache_length=cache.length,max_logit_error=err,
                       max_k_error=kv_error,max_v_error=v_error,next_token_equal=same))
    context=np.concatenate((context,np.argmax(got,axis=-1)[:,None]),axis=1)
workload=check_decode_workload(cached.exec.calls,spec,2,3,1)
decode=[c for c in cached.exec.calls if c["phase"]=="decode"]
for step in range(2):
    calls=[c for c in decode if c["token"]==step]
    assert sum(c["name"]=="qkv" for c in calls)==12
    assert sum(c["name"]=="attention_scores" for c in calls)==12
    assert sum(c["name"]=="attention_values" for c in calls)==12
    assert sum(c["name"]=="kv_update" for c in calls)==12
print("MODEL_RESULT",json.dumps(dict(spec=spec.as_dict(),data="deterministic_untrained",
                                     seed=seed,checks=checks,workload=workload,passed=True)))
