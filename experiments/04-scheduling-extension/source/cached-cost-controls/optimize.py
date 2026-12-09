"""Measure the effect of using expected savings for an offline fixed placement."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median
from time import thread_time_ns
from types import SimpleNamespace

from protected import (BASE, PAY, RANGE, ROOT, Hardware, OPS, Policy, get_setup, load_csv, load_profile,
                       plan, rows_at, save_csv, signature, total_ticks)

HOST_TYPICAL_RESERVE_NS = 5_000
CONTROL_REPEATS = 102
REQUESTS_PER_REPEAT = 4
CASES = {
    "near_previous": (BASE/"isolated-near-paper_ema","near","static_prior",4),
    "distance7": (PAY/"distance7-paper_ema","distance7","static_prior",24),
    "distance25": (PAY/"distance25-paper_ema",PAY/"distance25-gate_shared","gate_shared",24),
}


def expected_placement(hw, meta, profile, calibration, steps, bias, penalties):
    if profile is None or signature(meta)!=profile.signature or meta["growth"] or not steps:
        return None,0.
    spec,grid,priors=get_setup(hw,SimpleNamespace(**meta),calibration,steps,penalties)
    original=Policy("paper_ema",hw,spec,meta["batch"],meta["context"],meta["capacity"],grid,priors,bias,50)
    physical=defaultdict(list)
    for item in calibration:
        physical[item["layer"],item["operator"]].append(item["actual_ticks"])
    estimated=0.
    routes={}
    for (layer,op), observations in physical.items():
        p=median(observations)
        g=grid[op][0]
        routes[layer,op]="pim" if p<g else "gpu"
        initial,_=original.choose(layer,op,0,g)
        if initial!=routes[layer,op]:
            window=original.ema[layer,op].ratios.maxlen
            estimated+=abs(p-g)*(steps if initial=="gpu" else min(steps,window))
    state=steps*max(1000.,profile.shared_upper_ns_per_step*.01)
    net=estimated*1e9/hw.tick_hz-state-HOST_TYPICAL_RESERVE_NS
    return (routes if net>0 else None),net


def admit(routes, expected, guarded, reserve_ns, use_padded_margin):
    margin = expected
    if use_padded_margin and guarded.reason in ("fixed_placement","ema_insufficient_saving"):
        margin = min(margin, guarded.operator_saving_floor_ns
                     -guarded.shared_reserve_ns-HOST_TYPICAL_RESERVE_NS)
    return (routes if margin > reserve_ns else None), margin


def read_arm(folder, arm):
    result=json.loads((folder/f"{arm}.json").read_text())
    config=json.loads((folder/"run-config.json").read_text())
    events=rows_at(folder/f"{arm}.csv")
    assert result["status"]=="passed" and total_ticks(events)==result["device_ticks"]
    assert len(events)==result["steps"]*result["layers"]*2==sum(result["checks"].values())
    return config,result,events


def scope_pair(base, alternative, arm):
    cfg0,meta0,rows0=read_arm(base,"paper_ema")
    cfg1,meta1,rows1=read_arm(alternative,arm)
    assert {k:cfg0[k] for k in ("bias","gpu_penalties","hardware","calibration")}=={
            k:cfg1[k] for k in ("bias","gpu_penalties","hardware","calibration")}
    keys=("input_sha256","initialization","warmup_ticks","tick_hz","layout_rows","steps","batch","model","capacity")
    assert all(meta0[k]==meta1[k] for k in keys)
    assert all(a["device"]=="gpu" and (a["step"],a["layer"],a["operator"],a["gpu_ticks"])==
                 (b["step"],b["layer"],b["operator"],b["gpu_ticks"]) for a,b in zip(rows0,rows1,strict=True))
    return cfg0,meta0,rows0,rows1


def consume(compiled_schedule):
    # The plan is already materialized. A runtime feeds the fixed destinations
    # to the common launch path; profile construction and policy are offline.
    for destination in compiled_schedule:
        current = destination
    return current


def cpu_pairs(base, alternative, seed):
    rng=random.Random(seed)
    out=[]
    for pair in range(CONTROL_REPEATS):
        times={}
        for candidate in ((False,True) if rng.getrandbits(1) else (True,False)):
            schedule=alternative if candidate else base
            t0=thread_time_ns()
            for _ in range(REQUESTS_PER_REPEAT):
                consume(schedule)
            times[candidate]=(thread_time_ns()-t0)/REQUESTS_PER_REPEAT
        out.append((times[False],times[True]))
    return out


def compare_controlled(hw, live_directory, args):
    before=load_csv(PAY/"measured/horizons.csv")
    protected_profile,train,_=load_profile(BASE/"gpt2-b1-c128",hw)
    outputs=[]
    samples=[]
    for case,(old,other,arm,endpoint) in CASES.items():
        candidate=other if isinstance(other,Path) else live_directory/other
        config,meta,raw0,raw1=scope_pair(old,candidate,arm)
        assert config["hardware"]==hw.data
        steps_to_test=[int(r["steps"]) for r in before if r["case"]==case
                       and r["status"]=="paired_live_prefix" and int(r["probes"])]
        assert endpoint in steps_to_test
        for steps in steps_to_test:
            a=[r for r in raw0 if r["step"]<steps]
            b=[r for r in raw1 if r["step"]<steps]
            total0,total1=(total_ticks(r)*1e9/hw.tick_hz for r in (a,b))
            relaxed,conservative=expected_placement(hw,meta,protected_profile,train,steps,
                                                   config["bias"],config["gpu_penalties"]),plan(
                    hw,meta,protected_profile,train,steps,config["bias"],config["gpu_penalties"])
            proposed,expected=relaxed
            routes,margin=admit(proposed,expected,conservative,args.extra_reserve_us*1000,
                                args.use_padded_margin)
            for routine in (routes,conservative.routes):
                if routine is not None:
                    assert all(row["device"]==routine[row["layer"],row["operator"]] for row in b)
            times=cpu_pairs(tuple(x["device"] for x in a),tuple(x["device"] for x in b),
                            62413+steps+len(case)+args.cpu_seed_offset)
            per_case=[]
            for repetition,(cpu0,cpu1) in enumerate(times):
                ref=total0+cpu0
                alt=total1+cpu1
                data=dict(case=case,steps=steps,repeat=repetition,static_total_ns=ref,
                          direct_total_ns=alt,strict_total_ns=alt if conservative.routes else ref,
                          optimized_total_ns=alt if routes else ref)
                per_case.append(data)
            samples.extend(per_case)
            out=dict(case=case,steps=steps,endpoint=steps==endpoint,shape="GPT-2 B1/C128 all 12 layers",
                     baseline_device_ns=total0,candidate_device_ns=total1,
                     direct_device_saved_ns=total0-total1,expected_new_net_ns=expected,admission_margin_ns=margin,
                     strict_selected=conservative.routes is not None,optimized_selected=routes is not None,
                     stats_repeats=CONTROL_REPEATS)
            for col in ("direct","strict","optimized"):
                values=[d["static_total_ns"]/d[col+"_total_ns"] for d in per_case]
                out[col+"_p50_speedup"]=median(values)
                out[col+"_slow_pairs"]=sum(x<1. for x in values)
                out[col+"_worst_speedup"]=min(values)
            outputs.append(out)
    assert len(outputs)==44
    case_endpoints={(case,v[-1]) for case,v in CASES.items()}
    grouped=defaultdict(list)
    for r in samples:
        if (r["case"],r["steps"]) in case_endpoints:
            grouped[r["repeat"]].append(r)
    aggregate=[]
    for repeat, group in grouped.items():
        assert len(group)==3
        orig=sum(r["static_total_ns"] for r in group)
        aggregate.append(dict(repeat=repeat,baseline_ns=orig,
                              strict_ns=sum(r["strict_total_ns"] for r in group),
                              optimized_ns=sum(r["optimized_total_ns"] for r in group),
                              direct_ns=sum(r["direct_total_ns"] for r in group)))
    return outputs,samples,aggregate


def compare_native(hw,args):
    original=load_csv(RANGE/"initial-estimate-sweep.csv")
    by_workload={}
    for name in dict.fromkeys(r["workload"] for r in original):
        d=BASE/name
        profile,cal,cal_info=load_profile(d,hw)
        val=json.loads((d/"validation.json").read_text())
        assert signature(val)==profile.signature and cal_info["input_sha256"]!=val["input_sha256"]
        actual=rows_at(d/"validation.csv")
        by_workload[name]=val,profile,cal,actual
    out=[]
    for r in original:
        name,steps,bias=r["workload"],int(r["steps"]),int(r["initial_pim_error_percent"])
        v,p,c,a=by_workload[name]
        no_wait=dict.fromkeys(OPS,0)
        proposed,forecast=expected_placement(hw,v,p,c,steps,bias/100,no_wait)
        guarded=plan(hw,v,p,c,steps,bias/100,no_wait)
        routes,margin=admit(proposed,forecast,guarded,args.extra_reserve_us*1000,args.use_padded_margin)
        device0=float(r["paper_ema_device_ms"])*1e6
        device1=device0
        if routes is not None:
            device1=1e9/hw.tick_hz*sum(e["common_ticks"]+
                        (e["actual_ticks"] if routes[e["layer"],e["operator"]]=="pim" else e["gpu_ticks"])
                        for e in a if e["step"]<steps)
        out.append(dict(workload=name,steps=steps,initial_pim_error_percent=bias,chosen=bool(routes),
                        predicted_net_ns=forecast,admission_margin_ns=margin,actual_saved_device_ns=device0-device1,
                        device_speedup=device0/device1,
                        speedup_with_control_reserve=device0/(device1+(HOST_TYPICAL_RESERVE_NS if routes else 0))))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("live",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--extra-reserve-us",type=float,default=0.)
    ap.add_argument("--use-padded-margin",action="store_true")
    ap.add_argument("--cpu-seed-offset",type=int,default=0)
    args=ap.parse_args()
    if args.extra_reserve_us<0:
        ap.error("Reserve must be nonnegative")
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    native=compare_native(hw,args)
    physical,raw,aggregate=compare_controlled(hw,args.live,args)
    args.out.mkdir(exist_ok=False,parents=True)
    save_csv(args.out/"native.csv",native)
    save_csv(args.out/"controlled.csv",physical)
    save_csv(args.out/"controlled-cpu-pairs.csv",raw)
    save_csv(args.out/"fixed-suite-pairs.csv",aggregate)
    print("native",len(native),"selected",sum(x["chosen"] for x in native),
          "bounds",min(x["speedup_with_control_reserve"] for x in native),
          max(x["speedup_with_control_reserve"] for x in native))
    for case,(_,_,_,endpoint) in CASES.items():
        rows=[r for r in physical if r["case"]==case]
        x=next(r for r in rows if r["steps"]==endpoint)
        print("endpoint",x)
        print(case,"selected",sum(r["optimized_selected"] for r in rows),"median speedup range",
              min(r["optimized_p50_speedup"] for r in rows),max(r["optimized_p50_speedup"] for r in rows),
              "slower pairs",sum(r["optimized_slow_pairs"] for r in rows),
              "worst",min(r["optimized_worst_speedup"] for r in rows))
    for key in ("strict","optimized","direct"):
        stat=[x["baseline_ns"]/x[key+"_ns"] for x in aggregate]
        print("fixed suite",key,"median speedup",median(stat),"minimum",min(stat))
    print("native speedup device min max",min(r["device_speedup"] for r in native),
          max(r["device_speedup"] for r in native))


if __name__=="__main__":
    main()
