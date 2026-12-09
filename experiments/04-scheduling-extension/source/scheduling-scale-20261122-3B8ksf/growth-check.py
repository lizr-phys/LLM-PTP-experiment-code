"""Estimate the growing-context pair using finished GPU times and both PIM endpoints."""
import csv
import json
from pathlib import Path
import re
from statistics import median

from admission import HARDWARE, Hardware, SPECS, read_profiles


def main():
    study=Path(__file__).resolve().parent
    holdout=read_profiles(study/"native-gpt-holdout")
    model="gpt2_small"
    b,c,k=16,480,512
    prefix=study/"gpt-b16-full"
    ref=json.loads((prefix/"paper-ema/result.json").read_text())
    inputs=json.loads((prefix/"inputs.json").read_text())
    if ref["pim_checks"] or ref["batch"]!=b or ref["context"]!=c or ref["output_steps"]!=32:
        raise ValueError("This replay needs all-GPU completion on the matched baseline")
    with (prefix/"paper-ema/tokens.csv").open(newline="") as f:
        ticks=[int(row["duration_ticks"]) for row in csv.DictReader(f)]
    if len(ticks)!=32 or sum(ticks)!=ref["simulated_ticks"]:
        raise ValueError("Original EMA did not complete the reference workload")
    start=holdout[model,b,c][k]["AS"]
    end=holdout[model,b,c+len(ticks)-1][k]["AS"]
    lo=start.pim+start.mirror
    hi=end.pim+end.mirror
    spec=SPECS[model]
    hw=Hardware(HARDWARE)
    times=[]
    pessimistic=[]
    for j,tick in enumerate(ticks):
        q=b*spec.hidden
        s=c+j
        gpu=hw.cost(2*q*(s+1),2*b*spec.heads*s,3*q*s,(b*spec.heads*s+3)//4).upper_ticks
        p=lo+(hi-lo)*j/(len(ticks)-1)
        times.append(round(tick-(gpu-p)*spec.layers))
        pessimistic.append(tick-(gpu-max(lo,hi))*spec.layers)
    setup=start.setup*spec.layers
    ctl=round(inputs["planner_ns"]*hw.tick_hz/1e9)
    original=sum(ticks)+ref["initialization_ticks"]
    log=(study/"gpt-b16-full.log").read_text()
    actual=[]
    for m in re.finditer(r"^DECODE candidate (\d+)/32 (\d+) ticks pim_checks=(\d+)",log,re.M):
        steps,t,checks=map(int,m.groups())
        if steps!=len(actual)+1 or checks!=steps*spec.layers:
            raise ValueError("Incomplete candidate step or incorrect PIM count")
        actual.append(t)
    observed={}
    if actual:
        j=len(actual)
        observed={"steps":j,"candidate_ticks":actual[-1],"reference_ticks":sum(ticks[:j]),
                  "device_speedup":sum(ticks[:j])/actual[-1],
                  "difference_vs_projected":actual[-1]/sum(times[:j])-1}
    print(json.dumps({"timing_scope":"Finished EMA graph, conditional interpolation of two verified PIM endpoints",
                      "setup_source":"native matched holdout at initial length",
                      "baseline_ms":original/hw.tick_hz*1000,"interpolated_setup_and_decode_ms":
                          (sum(times)+setup+ctl)/hw.tick_hz*1000,
                      "interpolated_ratio":original/(sum(times)+setup+ctl),
                      "pessimistic_within_endpoint_envelope_ratio":original/(sum(pessimistic)+setup+ctl),
                      "pim_endpoints_ticks":[lo,hi],"observed_prefix":observed},indent=2))


if __name__=="__main__":
    main()
