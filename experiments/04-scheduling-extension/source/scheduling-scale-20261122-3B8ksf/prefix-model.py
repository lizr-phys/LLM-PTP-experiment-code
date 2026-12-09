"""Score a read-only PIM key prefix and a growing GPU key suffix."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, paise_reference, read_profiles


def gpu_scores(hw, spec, batch, context):
    heads=batch*spec.heads
    kv=heads*context*spec.head_dim
    return hw.cost(2*(kv+heads*spec.head_dim),2*heads*context,3*kv,
                   (heads*context+3)//4)


def gpu_values(hw, spec, batch, context):
    heads=batch*spec.heads
    kv=heads*context*spec.head_dim
    out=heads*spec.head_dim
    return hw.cost(2*(kv+heads*context),2*out,3*kv,(out+3)//4)


def join_scores(hw, spec, batch, context):
    cells=batch*spec.heads*context
    return hw.cost(2*cells,2*cells,cells,(cells+255)//256)


@dataclass(frozen=True)
class PrefixPlan:
    profile: object
    rows: int
    layers: int
    active_tokens: int


def choose_prefix(hw, spec, batch, context, tiers, tokens, guard=.02, cold=True):
    # C is the number of valid entries after the first decode write. PIM
    # mirror setup occurs from the C-1 entries already available at admission.
    suffix=[gpu_scores(hw,spec,batch,t+1).upper_ticks for t in range(tokens)]
    full=[gpu_scores(hw,spec,batch,context+t).upper_ticks for t in range(tokens)]
    join=[join_scores(hw,spec,batch,context+t).upper_ticks for t in range(tokens)]
    capacity=hw.pim["data_rows"]
    first=next(iter(tiers.values()))["AS"]
    best=PrefixPlan(first,0,0,0)
    best_gain=0.
    for pair in tiers.values():
        p=pair["AS"]
        if p.capacity<context-1:
            continue
        n=min(spec.layers,capacity//p.rows)
        benefit=[u-v-j-(1+guard)*p.pim for u,v,j in zip(full,suffix,join,strict=True)]
        positive=sum(max(0,s) for s in benefit)-(p.setup if cold else 0)
        gain=n*positive
        if gain>best_gain:
            best=PrefixPlan(p,n*p.rows,n,sum(s>0 for s in benefit))
            best_gain=gain
    return best


def project(hw, spec, batch, context, tokens, ref, base, plan, measurement, cold):
    full_scores=[]
    prefix_scores=[]
    full_values=[]
    for j in range(tokens):
        live=context+j
        s=gpu_scores(hw,spec,batch,live).upper_ticks
        v=gpu_values(hw,spec,batch,live).upper_ticks
        p=measurement[plan.profile.capacity]["AS"]
        join=join_scores(hw,spec,batch,live).upper_ticks
        tail=gpu_scores(hw,spec,batch,j+1).upper_ticks
        predicted_split=plan.profile.pim*1.02+tail+join
        used_split=plan.layers if predicted_split<s else 0
        prefix_scores.append((spec.layers-used_split)*s+used_split*(p.pim+tail+join))
        full_scores.append(s)
        full_values.append(v)
    common=sum(gpu_common(hw,spec,batch,context+j,measurement[ref]["canonical_kv_ticks"])
               for j in range(tokens))
    # Give fixed capacity placement advance knowledge, resident reuse, and
    # the measured first-step PIM time for every step. This is an optimistic
    # fixed-layout reference and does not assert a hardware lower bound.
    wide=measurement[ref]
    gpu=sum(full_scores)+sum(full_values)
    relaxed=sum(min(g,wide["AS"].pim+wide["AS"].mirror) for g in full_scores)
    relaxed+=sum(min(g,wide["AV"].pim+wide["AV"].mirror) for g in full_values)
    incumbent=common
    for op,p,n,times in zip(NAMES,base.profiles,base.counts,(full_scores,full_values),strict=True):
        m=wide[op]
        incumbent+=sum(g*(spec.layers-n)+n*(m.pim+m.mirror if context+j<=p.capacity else g)
                       for j,g in enumerate(times))
        if cold:
            incumbent+=n*m.setup
    total=common+sum(prefix_scores)+spec.layers*sum(full_values)
    if cold:
        total+=plan.layers*measurement[plan.profile.capacity]["AS"].setup
    return dict(prefix_capacity=plan.profile.capacity if plan.layers else 0,prefix_layers=plan.layers,
                active_steps=plan.active_tokens,cold=int(cold),projected_ns=total/hw.tick_hz*1e9,
                vs_all_gpu=(common+gpu*spec.layers)/total,vs_static_nominal=incumbent/total,
                vs_optimistic_fixed_capacity=(common+relaxed*spec.layers)/total)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--test",type=Path)
    ap.add_argument("--tokens",type=int,nargs="+",default=(10,20,32,40,64,100,150,200,400))
    ap.add_argument("--output",type=Path,required=True)
    opts=ap.parse_args()
    train=read_profiles(opts.train)
    valid=read_profiles(opts.test) if opts.test else train
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    rows=[]
    for model,batch,context in sorted(train.keys() & valid.keys()):
        tri=train[model,batch,context]
        val=valid[model,batch,context]
        cp=tri.keys() & val.keys()
        if len(cp)<2:
            continue
        if opts.test and any(tri[c]["input_sha256"]==val[c]["input_sha256"]
                             or tri[c]["seed"]==val[c]["seed"] for c in cp):
            raise ValueError("Holdout repeats calibration input")
        ref=max(cp)
        spec=SPECS[model]
        baseline,_=paise_reference(tri[ref],hw,spec,batch,context,ref)
        for r in opts.tokens:
            if context+r-1>spec.max_sequence:
                continue
            for cold in (False,True):
                plan=choose_prefix(hw,spec,batch,context,{c:tri[c] for c in cp},r,cold=cold)
                rows.append(dict(model=model,batch=batch,context=context,tokens=r,reference_capacity=ref,
                                 holdout=int(opts.test is not None),
                                 **project(hw,spec,batch,context,r,ref,baseline,plan,val,cold)))
    if not rows:
        raise ValueError("No pair of measured capacities")
    with opts.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Projected {len(rows)} prefix schedules. GPU and PIM run serially in every projection.")


if __name__=="__main__":
    main()
