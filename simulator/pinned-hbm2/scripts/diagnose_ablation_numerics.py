#!/usr/bin/env python3
"""Audit old timing claims and isolate arithmetic-contract discrepancies.

No old source/result/tolerance is modified. Dense variants are diagnostics,
not a post-hoc replacement of the retained failed dense gate.
"""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
from paise.pretrained import GPT2Weights
from paise.hardware import Hardware
from gpt2_cached_reference import RawCachedGPT2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def measure(a,b):
    x=a.astype(np.float64);y=b.astype(np.float64)
    maximum=float(np.max(np.abs(x-y)));rel=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))
    return dict(max_abs=maximum,relative_l2=rel,abs_tolerance=.25,relative_tolerance=.02,
                passed=maximum<=.25 and rel<=.02,bitwise=a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes())
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();previous=Path(a.previous);out=Path(a.output);out.mkdir(exist_ok=False)
    plan=json.loads((previous/"plan.json").read_text());state=json.loads((previous/"study.json").read_text())
    weights=GPT2Weights(ROOT/plan["weights_dir"]);rows=[];cache_pass=True;start=time.monotonic()
    for batch in (1,4):
        run=Path(state["cases"][f"b{batch}-AB"]["out"])
        with np.load(run/"numerical.npz",allow_pickle=False) as actual:
            reference=RawCachedGPT2(weights.config,weights.file,weights.prefix)
            prompt=actual["prompt"];reference.forward(prompt[:,:-1]);token=prompt[:,-1:]
            for step in range(plan["output_length"]):
                got=reference.forward(token);z=got["logits"][:,-1,:]
                token=np.argmax(z,axis=-1).astype(np.int64)[:,None]
                metrics={n:measure(got[n][:,-1,:],actual[n][step]) for n in ("logits","hidden")}
                eq=token[:,0].tobytes()==actual["tokens"][step].tobytes()
                passed=eq and all(m["passed"] for m in metrics.values())
                cache_pass=cache_pass and passed
                rows.append(dict(batch=batch,step=step,metrics=metrics,tokens_equal=eq,passed=passed))
            for n,v in reference.final_kv().items():
                m=measure(v,actual[n]);rows.append(dict(batch=batch,tensor=n,metrics=m))
                cache_pass=cache_pass and m["passed"]
            print("RAW_CACHED",batch,"strict_pass",cache_pass,flush=True)
    # Known failing B4 context, frozen one-factor variants, not a tolerance search.
    source=(ROOT/"tests/gpt2_independent_reference.py").read_text()
    original=source
    assert source.count(".044715*a*a*a")==1
    power=source.replace(".044715*a*a*a",".044715*a**3")
    variants=[("dense_original",original),("dense_only_GELU_power",power)]
    arithmetic=power.replace('q.astype(np.float32)@k.astype(np.float32).swapaxes(-1,-2)',
        'np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),q.astype(np.float32),optimize=True)')
    arithmetic=arithmetic.replace('prob.astype(np.float32)@v.astype(np.float32)',
        'np.einsum("bhts,bhsd->bhtd",prob.astype(np.float32),v.astype(np.float32),optimize=True)')
    variants.append(("dense_GELU_and_reduction_contract",arithmetic))
    diagnosis=[]
    run=Path(state["cases"]["b4-AB"]["out"])
    with np.load(run/"numerical.npz",allow_pickle=False) as actual:
        ids=np.concatenate((actual["prompt"],actual["tokens"][:7].T),axis=1)
        for name,body in variants:
            namespace={};exec(compile(body,name,"exec"),namespace)
            got=namespace["full_reference"](ids,weights)
            metrics={n:measure(got[n][:,-1,:],actual[n][7]) for n in ("logits","hidden")}
            diagnosis.append(dict(variant=name,source_sha256=hashlib.sha256(body.encode()).hexdigest(),
                metrics=metrics,tokens_equal=bool(np.array_equal(np.argmax(got["logits"][:,-1,:],axis=-1),actual["tokens"][7]))))
            print("DENSE_VARIANT",name,{n:m["max_abs"] for n,m in metrics.items()},flush=True)
    # Reconstruct actual old argmax events instead of repeating the wrong prose.
    hw=Hardware(ROOT/plan["hardware"]);timing=[]
    for key,record in state["cases"].items():
        directory=Path(record["out"])
        with (directory/"operators.csv").open() as f:
            events=[e for e in csv.DictReader(f) if e["phase"]=="decode" and e["name"]=="argmax"]
        if len(events)!=plan["output_length"]:raise ValueError("missing/duplicated sampler event")
        batch=int(key[1:key.index("-")]);newcost=hw.elementwise("argmax",batch*50257,batch,50257,
            read_bytes=batch*50257*2,write_bytes=batch*8)
        oldticks=sum(int(e["duration_ticks"]) for e in events)
        timing.append(dict(case=key,actual_old_argmax_events=len(events),old_ticks=oldticks,
            old_read_bytes=sum(int(e["read_bytes"]) for e in events),
            old_write_bytes=sum(int(e["write_bytes"]) for e in events),
            corrected_write_bytes=plan["output_length"]*batch*8,
            corrected_sampler_ticks=plan["output_length"]*newcost.upper_ticks,
            correction_rule="same hardware argmax: full logits read, two compare/select vector ops per element, one int64 token per row"))
    report=dict(status="passed_independent_incremental_contract" if cache_pass else "failed_incremental_contract",
        independent_raw_cached=rows,dense_diagnostic_variants=diagnosis,
        old_dense_failure_retained=True,old_dense_gate=str(previous/"independent-reference/validation.json"),
        timing_erratum="Previous prose/CSV said argmax excluded, but trace contains it. Future runs correct token-index write volume, never add a duplicate sampler.",
        timing_audit=timing,weights_sha256=weights.sha256,old_plan_sha256=sha(previous/"plan.json"),
        convention="FP16 storage, FP32 GPU arithmetic; prefill127 then single-token steps; declared einsum reduction and GELU power evaluation; no production Transformer/KVCache/Weights.get",
        native_precision_certified=False,wall_seconds=time.monotonic()-start,
        source_sha256={n:sha(ROOT/n) for n in ("tests/gpt2_cached_reference.py","scripts/diagnose_ablation_numerics.py",
            "tests/gpt2_independent_reference.py","src/paise/model.py","src/paise/hardware.py")})
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    return 0 if cache_pass else 1
if __name__=="__main__":raise SystemExit(main())
