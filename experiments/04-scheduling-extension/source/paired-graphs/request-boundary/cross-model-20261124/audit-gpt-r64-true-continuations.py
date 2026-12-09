"""Score the original two GPT-2 R64 prompt sets against their true next words."""
from argparse import ArgumentParser
import csv
import json
from math import exp
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
ENGINE = run_path(str(HERE/"run-gpt-long-request.py"))
FIRST = run_path(str(HERE/"audit-gpt-c512-first-divergence.py"))
TEXT = run_path(str(HERE/"prepare-gpt-text.py"))
BASE = ENGINE["BASE"]
R64 = HERE/"gpt-c512-r64"
B,C,R = (ENGINE[k] for k in ("BATCH","CONTEXT","STEPS"))
READ, SHA = ENGINE["read"], ENGINE["digest"]


def assemble(checkpoint):
    """Recover exact labels from the local, already verified source texts."""
    encoder = TEXT["Encoder"](checkpoint)
    if encoder.encode("Hello, world!") != [15496,11,995,0]:
        raise ValueError("Tokenizer vocabulary or merges changed")
    tokenizer = READ(HERE/"gpt-text/inputs.json")
    for filename, key in (("vocab.json","weights_vocabulary_sha256"),
                          ("merges.txt","weights_merges_sha256")):
        if SHA(checkpoint/filename)!=tokenizer[key]:
            raise ValueError(f"Tokenizer hash changed for {filename}")
    sources = {}
    used = {}
    samples = []
    for i,prompt in ((1,HERE/"gpt-text/fixed-inputs.npy"),(2,R64/"input-2/prompts.npy")):
        metadata = READ(R64/f"input-{i}/config.json")
        manifest = metadata["prompts"]
        if SHA(prompt)!=manifest["token_file_sha256"]:
            raise ValueError("Original prompt file failed verification")
        data = []
        for book in manifest["book_sources"]:
            key = book["book"]
            raw = HERE/"gpt-text"/f"pg{key}.txt"
            if SHA(raw)!=book["sha256"]:
                raise ValueError("The original book source changed")
            if key not in sources:
                normalized = TEXT["normalized_text"](raw)
                encoded = encoder.encode(normalized)
                if encoder.decode(encoded)!=normalized:
                    raise ValueError(f"Tokenizer did not round-trip source {key}")
                sources[key] = encoded
            encoded = sources[key]
            if len(encoded)!=book["encoded_tokens"]:
                raise ValueError("Encoded source length changed")
            for start,stop in book["windows"]:
                end = stop+R
                existing = used.setdefault(key,[])
                if stop-start!=C or end>len(encoded) or any(a<end and start<b for a,b in existing):
                    raise ValueError("An original prompt plus its continuation is not a disjoint text window")
                existing.append((start,end))
                data.append(encoded[start:end])
        array = np.asarray(data,dtype=np.int32)
        original = np.load(prompt,allow_pickle=False)
        if (array.shape!=(B,C+R) or not np.array_equal(array[:,:C],original)
                or not np.array_equal(array[:,C-1],[r for r in original[:,-1]])):
            raise ValueError("True labels did not extend the exact matched R64 prompts")
        samples.append((array,metadata))
    return samples


def log_prob(logits):
    x = logits.astype(np.float64)
    x -= x.max(axis=-1,keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1,keepdims=True))


def compare(k, step, target, old, new):
    rank = np.arange(len(target))
    a,b=log_prob(old),log_prob(new)
    x,y=old.argmax(-1),new.argmax(-1)
    nll_a,nll_b=-a[rank,target],-b[rank,target]
    kl=np.sum(np.exp(a)*(a-b),axis=-1)
    gap=np.max(np.abs(old.astype(np.float32)-new.astype(np.float32)),axis=-1)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.all(kl>=-1e-12)):
        raise ValueError("Invalid same-history score or KL divergence")
    return [dict(input=k,step=step,sequence=i+1,label=int(target[i]),
                 baseline_nll=float(nll_a[i]),candidate_nll=float(nll_b[i]),
                 kl_nats=max(0.,float(kl[i])),max_logit_gap=float(gap[i]),
                 argmax_agreement=int(x[i]==y[i]),baseline_hits_label=int(x[i]==target[i]),
                 candidate_hits_label=int(y[i]==target[i])) for i in range(len(target))]


def logits_over_time(model,cache,data,cap,hw,setup,profiles,mode):
    prefix = BASE["prefix"]
    backend = BASE["helper"].ReconstructionBackend(hw,BASE["ROOT"])
    stats = BASE["Statistics"](backend)
    use_pim = mode=="candidate"
    cls = BASE["NumericPrefix"] if use_pim else prefix.full.CapacityExecutor
    options = dict(prefix_tokens=C-1,read_only=BASE["NAMES"].values()) if use_pim else {}
    exe=cls(model.spec,hw,backend,stats,"paise",B,C-1,"as_av",cap,
            frontend="atu_forward",output_path="active",atu_parameters=setup,
            verify_pim=False,**options)
    model.exec=exe
    installed = model.spec.layers if use_pim else 0
    try:
        exe.load_plan(BASE["Allocation"](profiles,(installed,installed)),cache,C)
        for step in range(R):
            expr = C+step
            if cache.length!=expr-1:
                raise ValueError("The numerical context no longer matches the label")
            exe.calls.clear()
            stats.events.clear()
            exe.next_token(step,C)
            raw=model.forward(data[:,expr-1:expr],cache)
            ENGINE["check_decode_workload"]([row|{"token":0} for row in exe.calls],
                                            model.spec,1,expr,B)
            logits=raw[:,0,:]
            if logits.shape!=(B,model.spec.vocab) or not np.isfinite(logits).all():
                raise ValueError("The decoder did not form finite logits for every output")
            model.last_attention.clear()
            if (step+1)%8==0:
                print(f"QUALITY {mode} {step+1}/{R}",flush=True)
            yield logits
        if use_pim and (exe.split_counts!=dict.fromkeys(BASE["NAMES"],model.spec.layers*R)
                        or exe.exact_checks!=4):
            raise ValueError("Not every candidate layer used verified numerical AS/AV")
    finally:
        backend.close()


def summarize(rows):
    n=len(rows)
    base = sum(r["baseline_nll"] for r in rows)/n
    trial = sum(r["candidate_nll"] for r in rows)/n
    per_prompt=[]
    for j in range(1,B+1):
        values=[r for r in rows if r["sequence"]==j]
        per_prompt.append(sum(r["candidate_nll"]-r["baseline_nll"] for r in values)/len(values))
    return dict(scored_positions=n,mean_nll_nats=dict(baseline=base,candidate=trial),
                perplexity=dict(baseline=exp(base),candidate=exp(trial)),
                relative_perplexity_change=exp(trial-base)-1,
                kl_baseline_to_candidate_nats=dict(mean=sum(r["kl_nats"] for r in rows)/n,
                                                   maximum=max(r["kl_nats"] for r in rows)),
                per_sequence_nll_delta_range=[min(per_prompt),max(per_prompt)],
                matched_argmax=sum(r["argmax_agreement"] for r in rows),
                matched_real_next_token=dict(baseline=sum(r["baseline_hits_label"] for r in rows),
                                             candidate=sum(r["candidate_hits_label"] for r in rows)),
                maximum_logit_error=max(r["max_logit_gap"] for r in rows))


def evaluate(case,checkpoint,setup,samples,destination):
    data, reference = samples[case-1]
    model_type = BASE["SPECS"]["gpt2_small"]
    weights = BASE["GPT2Weights"](checkpoint)
    if weights.sha256!=reference["model_checkpoint_sha256"]:
        raise ValueError("The numerical checkpoint is not the pre-trained acceptance checkpoint")
    model = ENGINE["Transformer"](model_type,weights=weights)
    capacity = C+R-1
    cache = ENGINE["KVCache"](model_type,B,capacity)
    FIRST["warm_prefix"](model,cache,data)
    key = BASE["prefix"].full.digest
    immutable = key(cache.k[...,:C-1,:],cache.v[...,:C-1,:])
    if immutable!=reference["prompt_kv_sha256"]:
        raise ValueError("The common frozen prompt differs from the timing test")
    hw = BASE["Hardware"](BASE["HARDWARE"])
    configs = BASE["read_profiles"](BASE["KNOWN"]/"native-gpt")[(model_type.name,B,C)][512]
    profiles = tuple(configs[op] for op in BASE["NAMES"])
    reference_logits=np.empty((R,B,model_type.vocab),dtype=np.float16)
    for t,logits in enumerate(logits_over_time(model,cache,data,capacity,hw,setup,profiles,"baseline")):
        reference_logits[t]=logits
    cache.k[...,C-1:,:]=0
    cache.v[...,C-1:,:]=0
    cache.length=C-1
    examples=[]
    for t,logits in enumerate(logits_over_time(model,cache,data,capacity,hw,setup,profiles,"candidate")):
        examples.extend(compare(case,t+1,data[:,C+t],reference_logits[t],logits))
    if len(examples)!=B*R or key(cache.k[...,:C-1,:],cache.v[...,:C-1,:])!=immutable:
        raise ValueError("The candidate changed the work or the immutable K/V prefix")
    destination.mkdir()
    with (destination/"per-token.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
    result=dict(status="passed",scope="Same true text histories and unchanged numerical routes; no timing claim",
                input=case,model=model_type.name,layers=model_type.layers,batch=B,
                initial_context=C,observed_decode_steps=R,seed=reference["prompts"]["seed"],
                prompt_kv_sha256=immutable,normalized_tokens_sha256=key(data),
                weights_sha256=weights.sha256,source_sha256=SHA(Path(__file__)),
                **summarize(examples))
    ENGINE["write"](destination/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


def main(case,out):
    settings=READ(BASE["prefix"].full.BASELINE)
    checkpoint=BASE["ROOT"]/settings["weights_dir"]
    samples=assemble(checkpoint)
    if case is None:
        print("Matched 32 disjoint prompt plus real continuation spans",
              [BASE["prefix"].full.digest(a) for a,_ in samples],flush=True)
    else:
        if out is None:
            raise ValueError("A distinct evidence directory is required")
        evaluate(case,checkpoint,settings["atu_parameters"],samples,out)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=int,choices=(1,2))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    main(args.input,args.out)
