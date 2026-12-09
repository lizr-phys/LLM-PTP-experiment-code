"""Common PAISE denominator with identical growing contexts for each Figure 7 point."""
import argparse
import csv
import importlib.util
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, paise_reference, read_profiles
from paise.feedback_rule_study import feedback_score
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_warmstart import WarmStartFeedback


POINTS=(10,20,32,40,60,80,100,150,200,250,300,350,400)


def model():
    spec=importlib.util.spec_from_file_location("fig7_dual_model",Path(__file__).with_name("choose-dual-prefix.py"))
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load prefix path model")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def reference(hw,ctl,key,train,observed,tokens,mode):
    name,b,c=key
    spec=SPECS[name]
    k=max(train)
    time=observed[k]
    base,scores=paise_reference(train[k],hw,spec,b,c,k)
    total=sum(time[op].setup*n for op,n in zip(NAMES,base.counts,strict=True))
    if any(p.capacity<c+tokens-1 and n
           for p,n in zip(base.profiles,base.counts,strict=True)):
        raise ValueError("Fixed layout cannot finish the work")
    ctl_dispatch=hw.cost(32,8,8,1,descriptor=False).upper_ticks
    ctl_feedback=hw.cost(80,24,20,1,descriptor=False).upper_ticks
    states={op:WarmStartFeedback(.8,8) if mode=="w8" else EMAFeedback(.8,8)
            for op in NAMES}
    for step in range(tokens):
        context=c+step
        total+=gpu_common(hw,spec,b,context,time["canonical_kv_ticks"])
        for op,n,score in zip(NAMES,base.counts,scores,strict=True):
            f=ctl.prefix.gpu_scores if op=="AS" else ctl.prefix.gpu_values
            gpu=f(hw,spec,b,context).upper_ticks
            actual=time[op]
            expected=train[k][op]
            state=states[op]
            total+=gpu*(spec.layers-n)+n*actual.mirror
            if not n:
                continue
            if mode=="static":
                total+=n*actual.pim
            else:
                costs=expected.pim+expected.mirror
                route=feedback_score("algorithm1_subtract",score,costs,gpu,state.eta)>0
                if route and (mode=="ema" or state.observations<8):
                    state.observe(actual.pim+actual.mirror,costs)
                total+=n*(ctl_dispatch+(actual.pim+ctl_feedback if route else gpu))
    return total


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",type=Path,nargs="+",required=True)
    ap.add_argument("--test",type=Path,nargs="+",required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if len(args.train)!=len(args.test):
        raise ValueError("Training and holdout folders must be paired")
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    ctl=model()
    records=[]
    for prior,hold in zip(args.train,args.test,strict=True):
        source=read_profiles(prior)
        test=read_profiles(hold)
        for key in sorted(source.keys() & test.keys()):
            name,b,c=key
            spec=SPECS[name]
            if source[key].keys()!=test[key].keys() or len(test[key])<2:
                raise ValueError("Need the same measured PIM capacities")
            for k,r in source[key].items():
                if r["seed"]==test[key][k]["seed"] or r["input_sha256"]==test[key][k]["input_sha256"]:
                    raise ValueError("Paired validation needs independent inputs")
            for steps in POINTS:
                if c+steps-1>min(spec.max_sequence,max(source[key])):
                    continue
                base=reference(hw,ctl,key,source[key],test[key],steps,"static")
                ema=reference(hw,ctl,key,source[key],test[key],steps,"ema")
                w8=reference(hw,ctl,key,source[key],test[key],steps,"w8")
                plan=ctl.select(hw,spec,b,c,source[key],steps,True,NAMES)
                new=ctl.estimate(hw,spec,b,c,steps,plan,test[key],True)
                records.append(dict(model=name,batch=b,context=c,tokens=steps,completed_tokens=b*steps,
                                    timing_scope="full model projection; native PIM at initial context; grows GPU work",
                                    paise_ticks=base,ema_ticks=ema,w8_ticks=w8,dual_prefix_ticks=new,
                                    ema_speedup_vs_PAISE=base/ema,w8_speedup_vs_PAISE=base/w8,
                                    dual_prefix_speedup_vs_PAISE=base/new,dual_prefix_vs_ema=ema/new))
    with args.output.open("x",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(f"{len(records)} matched Figure 7 projections. PIM at anchor geometry; setup included.")


if __name__=="__main__":
    main()
