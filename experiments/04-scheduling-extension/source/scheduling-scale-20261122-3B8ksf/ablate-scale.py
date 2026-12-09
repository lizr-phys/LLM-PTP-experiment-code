"""Separate capacity selection from the choice of online estimator."""
import argparse
import csv
from pathlib import Path

from admission import HARDWARE, Hardware, NAMES, SPECS, choose, paise_reference, read_profiles, run


FIG7=(10,20,40,60,80,100,150,200,250,300,350,400)


def cases(hw,key,tiers,validation,cap,steps,cold):
    model,batch,context=key
    spec=SPECS[model]
    wide,score=paise_reference(tiers[cap],hw,spec,batch,context,cap)
    best=choose(tiers,context,steps,spec.layers,hw.pim["data_rows"],cold,guard=.02,growth=True)
    # Preserve the capacity plan, placement and identical priors for this EMA.
    # This isolates the remaining controller's contribution at the chosen size.
    measured_score={}
    for op,profile in zip(NAMES,best.profiles,strict=True):
        k=profile.capacity
        if k not in measured_score:
            measured_score[k]=paise_reference(tiers[k],hw,spec,batch,context,k)[1]
    sharing=tuple(measured_score[profile.capacity][i] for i,profile in enumerate(best.profiles))
    least=min((k for k in tiers if context+steps-1<=k),default=max(tiers))
    simple,simple_score=paise_reference(tiers[least],hw,spec,batch,context,least)
    fixed=choose({cap:validation[cap]},context,steps,spec.layers,hw.pim["data_rows"],cold,
                 growth=True)
    rows=[
        ("paise_wide",wide,score,"paise"),
        ("paper_ema_wide",wide,score,"paper_ema"),
        ("w8_wide",wide,score,"w8"),
        ("fixed_wide_oracle",fixed,score,"fixed_capacity_oracle"),
        ("min_capacity_ema",simple,simple_score,"paper_ema"),
        ("same_plan_ema",best,sharing,"paper_ema"),
        ("capacity_planner",best,sharing,"candidate"),
    ]
    for label,plan,incentives,rule in rows:
        outcome=run(hw,spec,batch,context,steps,plan,rule,incentives,cold,validation,True)
        yield dict(model=model,batch=batch,context=context,cold=int(cold),tokens=steps,arm=label,**outcome)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--test",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    training=read_profiles(args.train)
    verified=read_profiles(args.test) if args.test else training
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    records=[]
    for key in sorted(training.keys() & verified.keys()):
        train=training[key]
        test=verified[key]
        shared=sorted(train.keys() & test.keys())
        if len(shared)<2:
            continue
        if args.test and any(train[c]["seed"]==test[c]["seed"]
                             or train[c]["input_sha256"]==test[c]["input_sha256"] for c in shared):
            raise ValueError("Repeated data in a holdout cell")
        cap=max(shared)
        for steps in sorted(set(FIG7+(32,))):
            if key[2]+steps-1>min(SPECS[key[0]].max_sequence,cap):
                continue
            for cold in (False,True):
                records.extend(row|{"independent_holdout":args.test is not None}
                               for row in cases(hw,key,{k:train[k] for k in shared},test,cap,steps,cold))
    with args.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} full-graph projections; control, capacities and outputs matched")


if __name__=="__main__":
    main()
