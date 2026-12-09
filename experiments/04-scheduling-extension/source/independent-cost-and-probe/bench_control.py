"""Host CPU measurements over a complete dispatch sequence, outside gem5."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import median
from time import thread_time_ns
from types import SimpleNamespace

from evaluate import (Hardware,OPS,Policy,ROOT,get_setup,one_sample_value,penalty_targets,
                      rows_at,save_csv)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    scenario=SimpleNamespace(**json.loads((args.trace/"validation.json").read_text()))
    cal=rows_at(args.trace/"calibration.csv")
    test=rows_at(args.trace/"validation.csv")
    cases=[("native",32,0.,dict.fromkeys(OPS,0)),("native_bias",32,-.99,dict.fromkeys(OPS,0)),
           ("as_near",4,.05,penalty_targets(scenario,cal,.97,"AS")),
           ("as_wider",8,.10,penalty_targets(scenario,cal,.93,"AS"))]
    arms=("paise","paper_ema","w8","static_prior","gate","gate_shared")
    raw=[]
    random_order=random.Random(9604)
    for name,horizon,bias,penalty in cases:
        spec,grid,priors=get_setup(hw,scenario,cal,horizon,penalty)
        chosen=[(r["layer"],r["operator"],r["step"],grid[r["operator"]][r["step"]],r["actual_ticks"])
                for r in test if r["step"]<horizon]
        repeat_order=list(arms)*51
        random_order.shuffle(repeat_order)
        for arm in repeat_order:
            one_sample_value.cache_clear()
            begin=thread_time_ns()
            p=Policy(arm,hw,spec,scenario.batch,scenario.context,scenario.capacity,grid,priors,bias,50)
            setup=thread_time_ns()-begin
            begin=thread_time_ns()
            for layer,op,step,gpu,pim in chosen:
                device,_=p.choose(layer,op,step,gpu)
                p.observe(layer,op,step,device,pim if device=="pim" else gpu,gpu)
            dispatch=thread_time_ns()-begin
            raw.append(dict(scenario=name,policy=arm,calls=len(chosen),setup_ns=setup,dispatch_ns=dispatch,
                            total_ns=setup+dispatch,pim_observations=p.counters["posterior_updates"]))
    grouped=defaultdict(list)
    for record in raw:
        grouped[record["scenario"],record["policy"]].append(record)
    summary=[]
    for (scenario,arm),values in sorted(grouped.items()):
        summary.append(dict(scenario=scenario,policy=arm,calls=values[0]["calls"],repeats=len(values),
                            median_setup_ns=median(r["setup_ns"] for r in values),
                            median_dispatch_ns=median(r["dispatch_ns"] for r in values),
                            median_total_ns=median(r["total_ns"] for r in values)))
    args.output.mkdir(parents=True,exist_ok=False)
    save_csv(args.output/"samples.csv",raw)
    save_csv(args.output/"summary.csv",summary)
    print(len(raw),"timed loops")


if __name__=="__main__":
    main()
