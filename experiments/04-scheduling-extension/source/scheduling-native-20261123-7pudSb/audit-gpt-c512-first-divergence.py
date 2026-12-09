"""Audit whether the first GPT-2 greedy differences occur near competing logits."""
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from paise.model import KVCache, Transformer, check_decode_workload

HERE=Path(__file__).resolve().parent
work=run_path(str(HERE/"run-gpt-c512-greedy.py"))
B,C,R=(work[k] for k in ("B","C","R"))
RUN=HERE/"gpt-c512-greedy"


def read(path):
    return json.loads(path.read_text())


def token_log(arm):
    return [json.loads(line) for line in (RUN/f"{arm}.jsonl").read_text().splitlines()]


def warm_prefix(model, cache, corpus):
    # Use the reference model operators; prompt output logits are unused.
    for start in range(0,C-1,32):
        end=min(C-1,start+32)
        hidden=model.embed(corpus[:,start:end],start)
        for layer in range(model.spec.layers):
            hidden=model.forward_layer(hidden,cache,layer,start)
        cache.length=end
        model.exec.calls.clear()
        model.last_attention.clear()
        print(f"Matched divergence prefill {end}/{C-1}",flush=True)


def evaluate(model,cache,hw,setup,profiles,records,samples,mode):
    Statistics=work["Statistics"]
    prefix,helper,NAMES,Allocation=(work[k] for k in ("prefix","helper","NAMES","Allocation"))
    use_prefix=mode=="prefix"
    backend=helper.ReconstructionBackend(hw,work["ROOT"])
    implementation=work["NumericPrefix"] if use_prefix else prefix.full.CapacityExecutor
    opts=dict(prefix_tokens=C-1,read_only=NAMES.values()) if use_prefix else {}
    exe=implementation(model.spec,hw,backend,Statistics(backend),"paise",B,C-1,"as_av",
                       cache.capacity,frontend="atu_forward",output_path="active",
                       atu_parameters=setup,verify_pim=False,**opts)
    model.exec=exe
    saved={}
    try:
        n=model.spec.layers if use_prefix else 0
        exe.load_plan(Allocation(profiles,(n,n)),cache,C)
        for step in range(max(samples)+1):
            if cache.length!=C+step-1:
                raise ValueError("A selected context was shifted")
            exe.calls.clear()
            exe.stats.events.clear()
            exe.next_token(step,C)
            tokens=np.array(records[step]["input"],dtype=np.int32).reshape(B,1)
            logits=model.forward(tokens,cache)[:,0]
            check_decode_workload([row|{"token":0} for row in exe.calls],model.spec,1,C+step,B)
            if step in samples:
                for row in samples[step]:
                    saved[row]=logits[row].astype(np.float64)
                    if not np.isfinite(saved[row]).all():
                        raise ValueError("Invalid logits in same-history comparison")
            model.last_attention.clear()
            print(f"Matched divergence {mode} {step+1}/{max(samples)+1}",flush=True)
    finally:
        backend.close()
    return saved


def scores(old,new,preferred_old,preferred_new):
    def log_prob(values):
        m=values.max()
        return values-m-np.log(np.exp(values-m).sum())
    a,b=log_prob(old),log_prob(new)
    return dict(gpu_logit_margin_between_choices=float(old[preferred_old]-old[preferred_new]),
                prefix_logit_margin_between_choices=float(new[preferred_new]-new[preferred_old]),
                largest_absolute_logit_difference=float(np.max(np.abs(old-new))),
                kl_from_gpu=float(np.sum(np.exp(a)*(a-b))))


def main():
    exit_code=(HERE/"gpt-c512-greedy.exit").read_text().strip()
    accepted=read(RUN/"acceptance.json")
    original,alternative=(token_log(arm) for arm in ("gpu","prefix"))
    if exit_code!="0" or accepted["status"]!="passed" or len(original)!=R or len(alternative)!=R:
        raise ValueError("Missing completed paired generation")
    examples=accepted["per_request_first_difference"]
    samples={}
    for row,step in enumerate(examples):
        if step is None:
            continue
        samples.setdefault(step-1,[]).append(row)
        for i in range(step):
            if original[i]["input"][row]!=alternative[i]["input"][row]:
                raise ValueError("The chosen pair does not have a shared history")
    if not samples:
        raise ValueError("No distinct choices for a same-history check")
    cfg=read(work["prefix"].full.BASELINE)
    spec=work["SPECS"]["gpt2_small"]
    weights=work["GPT2Weights"](work["ROOT"]/cfg["weights_dir"])
    corpus=np.load(HERE/"gpt-text/fixed-inputs.npy",allow_pickle=False)
    model=Transformer(spec,weights=weights)
    cap=C+R-1
    cache=KVCache(spec,B,cap)
    warm_prefix(model,cache,corpus)
    digest=work["prefix"].full.digest
    initial=digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:])
    if initial!=read(RUN/"comparison.json")["paired_numeric_prefix_kv_sha256"]:
        raise ValueError("The two prompt initializations differ")
    prior=work["read_profiles"](work["KNOWN"]/"native-gpt")[(spec.name,B,C)][512]
    profiles=tuple(prior[op] for op in work["NAMES"])
    hw=work["Hardware"](work["HARDWARE"])
    setup=cfg["atu_parameters"]
    a=evaluate(model,cache,hw,setup,profiles,original,samples,"gpu")
    cache.k[...,C-1:,:]=0
    cache.v[...,C-1:,:]=0
    cache.length=C-1
    b=evaluate(model,cache,hw,setup,profiles,original,samples,"prefix")
    comparison=[]
    for row,step in enumerate(examples):
        if step is None:
            continue
        x=int(a[row].argmax())
        y=int(b[row].argmax())
        if (x,y)!=(original[step-1]["emitted"][row],alternative[step-1]["emitted"][row]) or x==y:
            raise ValueError("The analyzed step did not reproduce its first distinct choice")
        comparison.append(dict(request_index=row,output_step=step,gpu_token=x,prefix_token=y,
                               **scores(a[row],b[row],x,y)))
    if len(comparison)!=accepted["divergent_requests"]:
        raise ValueError("A distinct sequence has no same-history evidence")
    result=dict(status="passed",workload="Pretrained GPT-2 B16 C512, same-history first divergence",
                verified_prompt_kv_sha256=initial,requested_examples=len(comparison),cases=comparison,
                timing_scope="Numerical diagnostics; no latency charged or reported by this check")
    with (RUN/"first-divergence.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()

