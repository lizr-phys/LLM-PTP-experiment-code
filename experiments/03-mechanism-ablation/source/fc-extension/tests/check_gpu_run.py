"""Compare actual GPU-only decoding output against full-context recomputation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/"src"))
from paise.model import SPECS,Transformer,KVCache
p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args()
r=json.loads((a.run/"result.json").read_text());assert r["mode"]=="gpu_only"
z=np.load(a.run/"numerical.npz");spec=SPECS[r["model"]["name"]]
model=Transformer(spec,r["seed"]);context=z["prompt"].copy();checks=[]
for step in range(r["output_length"]):
    cache=KVCache(spec,r["batch"],context.shape[1])
    ref=model.forward(context,cache)[:,-1,:]
    err=float(np.max(np.abs(ref.astype(np.float32)-z["logits"][step].astype(np.float32))))
    assert err<=0.02 and np.array_equal(np.argmax(ref,axis=-1),z["tokens"][step])
    checks.append(dict(token=step,max_logit_error=err,next_token_equal=True))
    context=np.concatenate((context,z["tokens"][step][:,None]),axis=1)
ke=float(np.max(np.abs(cache.k.astype(np.float32)-z["k"].astype(np.float32))))
ve=float(np.max(np.abs(cache.v.astype(np.float32)-z["v"].astype(np.float32))))
assert ke<=0.01 and ve<=0.01
result=dict(passed=True,checks=checks,max_k_error=ke,max_v_error=ve,
    scope="actual saved tensors vs full-context deterministic reference; not pretrained certification")
(a.run/"numerical_reference_check.json").write_text(json.dumps(result,indent=2))
print("GPU_REFERENCE_RESULT",json.dumps(result))
