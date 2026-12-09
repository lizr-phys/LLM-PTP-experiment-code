"""Precompute the same one-sample rule for a fixed resident hardware state."""
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
from time import thread_time_ns
from types import SimpleNamespace

from evaluate import (Hardware, OPS, Policy, ROOT, get_setup, one_sample_value,
                      penalty_targets, posterior, rows_at, save_csv)


def prepare(priors, bias):
    table = {}
    for key, (original_values, sigma) in priors.items():
        values = tuple(x*(1+bias) for x in original_values)
        ratio = mean(values)
        table[key] = (("pim" if ratio<1. else "gpu"), ratio, values, sigma,
                      one_sample_value(values, sigma)[0])
    return table


class FixedDispatcher:
    def __init__(self, table, grid, host_ticks, dynamic):
        self.routes = {}
        self.pending = {}
        self.forced = set()
        horizon = len(grid["AS"])
        if any(len(set(times))!=1 or len(times)!=horizon for times in grid.values()):
            raise ValueError("This implementation requires a fixed geometry")
        for key, (default, ratio, values, noise, evsi) in table.items():
            g = grid[key[1]][0]
            immediate = max(0.,ratio-1.)*g + host_ticks
            if dynamic and (horizon-1)*g*evsi > immediate:
                self.routes[key]="pim"
                self.pending[key]=(values,noise)
                if default=="gpu":
                    self.forced.add(key)
            else:
                self.routes[key]=default

    def choose(self,layer,op,step,gpu):
        key=(layer,op)
        return self.routes[key], step==0 and key in self.forced

    def observe(self,layer,op,step,route,elapsed,gpu):
        if step==0 and route=="pim":
            key=(layer,op)
            item=self.pending.pop(key,None)
            if item is not None:
                ratio=posterior(*item,elapsed/gpu)
                self.routes[key]="pim" if ratio < 1. else "gpu"


def dispatch(policy, calls, verify=False):
    checked=[]
    for layer,op,step,gpu,pim in calls:
        device,probe=policy.choose(layer,op,step,gpu)
        policy.observe(layer,op,step,device,pim if device=="pim" else gpu,gpu)
        if verify:
            checked.append((device,probe))
    return checked


def main():
    folder=Path("gpt2-b1-c128")
    args=SimpleNamespace(**json.loads((folder/"validation.json").read_text()))
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    cal,actual=(rows_at(folder/f"{p}.csv") for p in ("calibration","validation"))
    scenarios=(("native",32,0.,dict.fromkeys(OPS,0)),
               ("near",4,.05,penalty_targets(args,cal,.97,"AS")),
               ("wider",8,.1,penalty_targets(args,cal,.93,"AS")),
               ("short",4,.08,penalty_targets(args,cal,.97,"AS")),
               ("biased",32,-.99,dict.fromkeys(OPS,0)))
    raw=[]
    all_checks=0
    for case,horizon,bias,penalties in scenarios:
        spec,grid,priors=get_setup(hw,args,cal,horizon,penalties)
        one_sample_value.cache_clear()
        begin=thread_time_ns()
        offline=prepare(priors,bias)
        offline_ns=thread_time_ns()-begin
        calls=[(r["layer"],r["operator"],r["step"],grid[r["operator"]][r["step"]],r["actual_ticks"])
               for r in actual if r["step"]<horizon]
        original=Policy("gate_shared",hw,spec,args.batch,args.context,args.capacity,grid,priors,bias,50)
        make={
            "lookup_static": lambda: FixedDispatcher(offline,grid,50*hw.tick_hz/1e9,False),
            "compiled_gate": lambda: FixedDispatcher(offline,grid,50*hw.tick_hz/1e9,True),
            "paper_ema": lambda: Policy("paper_ema",hw,spec,args.batch,args.context,args.capacity,
                                        grid,priors,bias,50),
        }
        checked=dispatch(make["compiled_gate"](),calls,True)
        assert checked==dispatch(original,calls,True)
        all_checks+=len(checked)
        schedule=list(make)*51
        random.Random(717).shuffle(schedule)
        for arm in schedule:
            start=thread_time_ns()
            controller=make[arm]()
            setup=thread_time_ns()-start
            start=thread_time_ns()
            dispatch(controller,calls)
            dispatch_ns=thread_time_ns()-start
            raw.append(dict(case=case,policy=arm,setup_ns=setup,dispatch_ns=dispatch_ns,
                            total_ns=setup+dispatch_ns,offline_gate_ns=offline_ns,
                            steps=horizon,calls=len(calls),forced_samples=sum(flag for _,flag in checked)))
    out=Path("compiled-control")
    out.mkdir(exist_ok=False)
    save_csv(out/"samples.csv",raw)
    summaries=[]
    for case,_,_,_ in scenarios:
        for arm in ("lookup_static","compiled_gate","paper_ema"):
            records=[r for r in raw if r["case"]==case and r["policy"]==arm]
            summaries.append(dict(case=case,policy=arm,**{
                key:median(r[key] for r in records) for key in (
                    "setup_ns","dispatch_ns","total_ns","offline_gate_ns","steps","calls","forced_samples")},
                    repeats=len(records)))
    save_csv(out/"summary.csv",summaries)
    print("Identical decisions",all_checks,"timed runs",len(raw))


if __name__=="__main__":
    main()
