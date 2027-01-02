"""Search whole calls and immutable AS/AV prefixes under the same bank budget."""
import argparse
import csv
from dataclasses import dataclass
import importlib.util
import sys
from pathlib import Path

from admission import HARDWARE, Hardware, NAMES, Profile, SPECS, gpu_common, read_profiles


def load_module(name,filename):
    path=Path(__file__).with_name(filename)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise ValueError("Could not import prefix cost equations")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


prefix=load_module("paired_prefix_model","prefix-model.py")
dual=load_module("paired_prefix_native","frozen-kv.py")


def tail_cost(hw,spec,batch,context,tail,op):
    if op=="AS":
        return (prefix.gpu_scores(hw,spec,batch,tail).upper_ticks+
                prefix.join_scores(hw,spec,batch,context).upper_ticks)
    return (dual.av_tail(hw,spec,batch,tail).upper_ticks+
            dual.av_join(hw,spec,batch).upper_ticks)


@dataclass(frozen=True)
class Tier:
    mode: str
    profile: Profile
    row_count: int
    gain: float
    active: tuple


def offer(hw, spec, op, mode, profile, batch, context, tokens, cold, guard, optimistic):
    base_cost=prefix.gpu_scores if op=="AS" else prefix.gpu_values
    base=tuple(base_cost(hw,spec,batch,context+j).upper_ticks for j in range(tokens))
    if mode=="prefix":
        costs=tuple((1+guard)*profile.pim+
                    tail_cost(hw,spec,batch,context+j,j+1,op) for j in range(tokens))
        active=tuple(j for j,(g,p) in enumerate(zip(base,costs,strict=True)) if g>p)
    else:
        costs=((1+guard)*(profile.pim+profile.mirror),)*tokens
        # The whole-call layout remains current until its capacity is reached.
        # Avoid leaving unmaintained positions and then reactivating it.
        fitting=range(profile.fit(context,tokens,True))
        if optimistic:
            active=tuple(j for j in fitting if base[j]>costs[j])
        else:
            active=tuple(fitting) if base[0]>costs[0] else ()
    gain=sum(base[j]-costs[j] for j in active)-(profile.setup if cold and active else 0)
    return Tier(mode,profile,profile.rows,gain,active)


def select(hw,spec,batch,context,tiers,tokens,cold,allow_prefix,guard=.02,optimistic=False):
    allowed=[("AS","whole"),("AV","whole")]
    allowed.extend((op,"prefix") for op in allow_prefix)
    options={op:[offer(hw,spec,op,mode,packed[op],batch,context,tokens,cold,guard,optimistic)
                 for candidate,mode in allowed if candidate==op for packed in tiers.values()]
             for op in NAMES}
    best=(options["AS"][0],options["AV"][0],0,0)
    max_rows=hw.pim["data_rows"]
    gain=0.
    used=0
    for k in options["AS"]:
        for v in options["AV"]:
            max_k=min(max_rows//k.row_count,spec.layers) if k.gain>0 else 0
            for nk in range(max_k+1):
                nv=min((max_rows-nk*k.row_count)//v.row_count,spec.layers) if v.gain>0 else 0
                total=nk*k.gain+nv*v.gain
                rows=nk*k.row_count+nv*v.row_count
                if total>gain or (total==gain and rows<used):
                    best=(k,v,nk,nv)
                    gain=total
                    used=rows
    return best


def estimate(hw,spec,batch,context,tokens,chosen,tape,cold):
    canonical=next(iter(tape.values()))["canonical_kv_ticks"]
    common=sum(gpu_common(hw,spec,batch,context+j,canonical) for j in range(tokens))
    total=common
    for op,decision,layers in zip(NAMES,chosen[:2],chosen[2:],strict=True):
        p=tape[decision.profile.capacity][op]
        active=set(decision.active)
        gpu_cost=prefix.gpu_scores if op=="AS" else prefix.gpu_values
        for j in range(tokens):
            g=gpu_cost(hw,spec,batch,context+j).upper_ticks
            if not layers or j not in active:
                total+=g*spec.layers
            elif decision.mode=="prefix":
                extra=tail_cost(hw,spec,batch,context+j,j+1,op)
                total+=g*(spec.layers-layers)+(p.pim+extra)*layers
            else:
                total+=g*(spec.layers-layers)+(p.pim+p.mirror)*layers
        if cold:
            total+=layers*p.setup
    return total


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--test",type=Path)
    ap.add_argument("--tokens",type=int,nargs="+",default=(10,32,64,100,200,400))
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    profiles=read_profiles(args.train)
    holdout=read_profiles(args.test) if args.test else profiles
    hw=Hardware(HARDWARE)
    rows=[]
    for model,batch,context in sorted(profiles.keys() & holdout.keys()):
        spec=SPECS[model]
        main=profiles[model,batch,context]
        valid=holdout[model,batch,context]
        keys=sorted(main.keys() & valid.keys())
        if len(keys)<2:
            continue
        tiers={c:main[c] for c in keys}
        if args.test and any(main[c]["input_sha256"]==valid[c]["input_sha256"] or
                             main[c]["seed"]==valid[c]["seed"] for c in keys):
            raise ValueError("Repeated inputs in holdout")
        for tokens in args.tokens:
            if context+tokens-1>spec.max_sequence:
                continue
            for cold in (False,True):
                candidates=(
                    ("whole_wide",{keys[-1]:tiers[keys[-1]]},()),
                    ("whole_all_tiers",tiers,()),
                    ("as_prefix",tiers,("AS",)),
                    ("as_av_prefix",tiers,("AS","AV")),
                    ("all_tiers_optimistic",tiers,()),
                )
                for family,options,enabled in candidates:
                    optimistic=family=="all_tiers_optimistic"
                    charge_setup=cold and not optimistic
                    guard=0 if optimistic else .02
                    k,v,nk,nv=select(hw,spec,batch,context,options,tokens,charge_setup,
                                     enabled,guard=guard,optimistic=optimistic)
                    choice=(k,v,nk,nv)
                    rows.append(dict(model=model,batch=batch,context=context,tokens=tokens,cold=int(cold),
                                     family=family,holdout=int(args.test is not None),as_mode=k.mode if nk else "gpu",
                                     as_capacity=k.profile.capacity if nk else 0,as_layers=nk,
                                     av_mode=v.mode if nv else "gpu",av_capacity=v.profile.capacity if nv else 0,av_layers=nv,
                                     as_steps=len(k.active) if nk else 0,av_steps=len(v.active) if nv else 0,
                                     projected_full_ticks=estimate(hw,spec,batch,context,tokens,choice,valid,charge_setup)))
    if not rows:
        raise ValueError("No matched physical capacity trials")
    with args.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} compiled scheduling cases. No GPU/PIM overlap assumed.")


if __name__=="__main__":
    main()
