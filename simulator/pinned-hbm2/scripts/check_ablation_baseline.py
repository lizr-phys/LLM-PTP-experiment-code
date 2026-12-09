#!/usr/bin/env python3
"""Check the new resource executor against the UNMODIFIED cached GPU baseline.

This does not erase or replace the independent dense-reference failure.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.model import SPECS,Transformer,KVCache,FunctionalExecutor
from paise.pretrained import GPT2Weights

def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args()
    study=Path(a.study);plan=json.loads((study/"plan.json").read_text())
    state=json.loads((study/"study.json").read_text())
    out=study/"cached-baseline-check";out.mkdir(exist_ok=False)
    weights=GPT2Weights(ROOT/plan["weights_dir"]);rows=[];passed=True;start=time.monotonic()
    for batch in plan["batches"]:
        run=Path(state["cases"][f"b{batch}-AB"]["out"])
        with np.load(run/"numerical.npz",allow_pickle=False) as actual:
            executor=FunctionalExecutor();model=Transformer(SPECS["gpt2_small"],plan["seed"],executor,weights=weights)
            cache=KVCache(model.spec,batch,plan["pim_kv_capacity"])
            prompt=actual["prompt"];model.forward(prompt[:,:-1],cache)
            token=prompt[:,-1:]
            for step in range(plan["output_length"]):
                executor.phase="decode";executor.token=step
                logits=model.forward(token,cache)[:,-1,:]
                token=np.argmax(logits,axis=-1).astype(np.int64)[:,None]
                equal=dict(logits=logits.tobytes()==actual["logits"][step].tobytes(),
                    hidden=model.last_hidden[:,0,:].tobytes()==actual["hidden"][step].tobytes(),
                    tokens=token[:,0].tobytes()==actual["tokens"][step].tobytes())
                rows.append(dict(batch=batch,step=step,equal=equal))
                passed=passed and all(equal.values())
            for name in ("k","v"):
                equal=getattr(cache,name)[...,:cache.length,:].tobytes()==actual[name].tobytes()
                rows.append(dict(batch=batch,tensor=name,equal=equal));passed=passed and equal
            print("CACHED_BASELINE",batch,passed,flush=True)
    report=dict(status="passed" if passed else "failed",kind="unmodified_functional_cached_baseline_not_independent_dense_model",
        rows=rows,dense_reference_failure_retained=True,wall_seconds=time.monotonic()-start,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ("scripts/check_ablation_baseline.py","src/paise/model.py","src/paise/pretrained.py")})
    (out/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    return 0 if passed else 1
if __name__=="__main__":raise SystemExit(main())

