#!/usr/bin/env python3
"""CPU-only PIM arithmetic diagnosis; no simulated time and no relaxed GPU gate."""
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from paise.model import Transformer,FunctionalExecutor,KVCache,SPECS
from paise.pretrained import GPT2Weights

class PIMArithmeticReference(FunctionalExecutor):
    """Independent logical-lane implementation of PIMBlock::mac's two FP16 rounds."""
    def scores(self,layer,k,q):
        if self.phase!="decode":return super().scores(layer,k,q)
        b,h,s,d=k.shape
        acc=np.zeros((b,h,s,4),np.float16)
        # Four lanes per head under group4 Interleaving. Kernel visits even
        # 128-column input tiles before odd tiles. GPT2 uses only two tiles.
        words=(d+3)//4
        order=[tile*8+j for parity in (0,1) for tile in range(parity,(words+7)//8,2)
               for j in range(8) if tile*8+j<words]
        for word in order:
            start=word*4;count=min(4,d-start)
            product=(k[...,start:start+count].astype(np.float32)*
                     q[:,:,0,start:start+count][:,:,None,:].astype(np.float32)).astype(np.float16)
            acc[...,:count]=(acc[...,:count].astype(np.float32)+product.astype(np.float32)).astype(np.float16)
        return acc.sum(axis=-1,dtype=np.float32)[:,:,None,:].astype(np.float16)

    def values(self,layer,v,prob):
        if self.phase!="decode":return super().values(layer,v,prob)
        b,h,s,d=v.shape
        total=np.zeros((b,h,d),np.float32)
        # ColumnSequential folds each 256 positions into an independent
        # PIM result; GPU sums 16 lanes and then those blocks in FP32.
        for block in range((s+255)//256):
            acc=np.zeros((b,h,d,16),np.float16)
            for start in range(block*256,min(s,(block+1)*256),16):
                count=min(16,s-start,(block+1)*256-start)
                product=(v[:,:,start:start+count,:].transpose(0,1,3,2).astype(np.float32)*
                         prob[:,:,0,start:start+count][:,:,None,:].astype(np.float32)).astype(np.float16)
                acc[...,:count]=(acc[...,:count].astype(np.float32)+product.astype(np.float32)).astype(np.float16)
            total+=acc.sum(axis=-1,dtype=np.float32)
        return total[:,:,None,:].astype(np.float16)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pim-run",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    run=(ROOT/a.pim_run).resolve();out=(ROOT/a.output_dir).resolve()
    if not run.is_relative_to(ROOT) or not out.is_relative_to(ROOT):p.error("Stay in PAISE")
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();config=json.loads((run/"config.json").read_text())
    args=config["arguments"]
    if args["model"] not in SPECS or args["offload_policy"]!="as_av":
        p.error("Reference requires a supported model and fixed AS+AV placement")
    actual=np.load(run/"numerical.npz")
    weights=GPT2Weights(ROOT/args["weights_dir"]) if args.get("weights_dir") else None
    spec=SPECS[args["model"]];ex=PIMArithmeticReference()
    model=Transformer(spec,args["seed"],ex,weights=weights)
    cache=KVCache(spec,args["batch_size"],args["input_length"]+args["output_length"]-1)
    prompt=actual["prompt"]
    if args["input_length"]>1:model.forward(prompt[:,:-1],cache)
    ex.phase="decode";token=prompt[:,-1:]
    checks=[];all_equal=True
    for step in range(args["output_length"]):
        logits=model.forward(token,cache)[:,-1,:]
        token=np.argmax(logits,axis=-1).astype(np.int64)[:,None]
        equal=np.array_equal(logits.view(np.uint16),actual["logits"][step].view(np.uint16))
        maximum=float(np.max(abs(logits.astype(np.float32)-actual["logits"][step].astype(np.float32))))
        hidden_equal=np.array_equal(model.last_hidden[:,0,:].view(np.uint16),actual["hidden"][step].view(np.uint16))
        tokens_equal=np.array_equal(token[:,0],actual["tokens"][step])
        checks.append(dict(token=step,logits_bitwise_equal=equal,max_abs_error=maximum,
                           hidden_bitwise_equal=hidden_equal,tokens_equal=tokens_equal))
        print("PIM_ARITHMETIC_REPLAY",checks[-1],flush=True)
        if not (equal and hidden_equal and tokens_equal):
            all_equal=False
            break
    cache_equal={key:np.array_equal(getattr(cache,key)[...,:cache.length,:].view(np.uint16),
                  actual[key][...,:cache.length,:].view(np.uint16)) for key in ("k","v")}
    state=dict(status="matched" if all_equal and all(cache_equal.values()) else "mismatch",
        scope="CPU-only diagnostic of logical PIM arithmetic; no device timing, no GPU tolerance change",
        checks=checks,cache_equal=cache_equal,wall_seconds=time.perf_counter()-start,
        original_run=str(run),original_gpu_gate_unchanged=True,
        numerical_sha256=digest(run/"numerical.npz"),versions_sha256=digest(run/"versions.json"),
        model=spec.name,input_length=args["input_length"],output_length=args["output_length"],
        source_sha256={str(path.relative_to(ROOT)):digest(path) for path in
            [Path(__file__),ROOT/"src/paise/model.py",ROOT/"src/paise/pretrained.py",
             ROOT/"vendor/gem5-pim/ext/pimsim/PIMSimulator/src/PIMBlock.cpp",
             ROOT/"vendor/gem5-pim/ext/pimsim/PIMSimulator/lib/half.h"]})
    (out/"diagnosis.json").write_text(json.dumps(state,indent=2)+"\n")
    print("DIAGNOSIS",out,state["status"],flush=True)
    return 0 if state["status"]=="matched" else 1
if __name__=="__main__":raise SystemExit(main())
