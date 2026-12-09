"""Compare both compiled runtime paths using the same useful task sequence."""
import csv
import math
from pathlib import Path
import random
from statistics import median
from time import thread_time_ns
from types import SimpleNamespace

from protected import (Hardware, HOST_RESERVE_NS, OPS, ROOT, closed_loop, get_setup, native,
                       plan, save_csv)
from compile_fixed import FixedDispatcher, dispatch
from evaluate import Policy

PAIRS = 51
BLOCK_SIZE = 4


def table_for(routes):
    return {key:(route,1.,(),0.,0.) for key,route in routes.items()}


def fixed_factory(routes,grid):
    table=table_for(routes)
    return lambda: FixedDispatcher(table,grid,0.,False)


def event_tuple(rows):
    return [(r["layer"],r["operator"],r["step"],r["gpu_ticks"],r["actual_ticks"]) for r in rows]


def quantile(values,p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def benchmark(name, make_original, make_guarded, ev, original_ns, guarded_ns, seed):
    order=random.Random(seed)
    sampled=[]
    for make in (make_original,make_guarded):
        dispatch(make(),ev)
    for j in range(PAIRS):
        times={}
        for active in ((False,True) if order.getrandbits(1) else (True,False)):
            start=thread_time_ns()
            factory=make_guarded if active else make_original
            for _ in range(BLOCK_SIZE):
                dispatch(factory(),ev)
            times[active]=(thread_time_ns()-start)/BLOCK_SIZE
        extra=times[True]-times[False]
        sampled.append(dict(case=name,pair=j,base_control_ns=times[False],guarded_control_ns=times[True],
                            extra_control_ns=extra,
                            speedup=(original_ns+times[False])/(guarded_ns+times[True])))
    speeds=[r["speedup"] for r in sampled]
    extra=[r["extra_control_ns"] for r in sampled]
    return dict(case=name,base_device_ns=original_ns,guarded_device_ns=guarded_ns,
                paired_batches=len(sampled),requests_per_batch=BLOCK_SIZE,
                speedup_p50=median(speeds),speedup_p10=quantile(speeds,.1),speedup_min=min(speeds),
                extra_control_p50_ns=median(extra),extra_control_p90_ns=quantile(extra,.9),
                extra_control_max_ns=max(extra),
                exceeds_50us_count=sum(x>HOST_RESERVE_NS for x in extra),
                slower_pair_count=sum(s<1 for s in speeds)),sampled


def native_measurements(rows, parts, hw):
    results=[]
    samples=[]
    for item in rows:
        if item["decision"]!="fixed_placement":
            continue  # The untouched EMA is dispatched directly for these workloads.
        name,steps,err=item["workload"],item["steps"],item["initial_pim_error_percent"]
        profile,cal,meta,validation=parts[name]
        params=SimpleNamespace(**meta)
        no_wait=dict.fromkeys(OPS,0)
        spec,grid,priors=get_setup(hw,params,cal,steps,no_wait)
        candidate=plan(hw,meta,profile,cal,steps,err/100,no_wait)
        assert candidate.routes is not None
        def original():
            return Policy("paper_ema",hw,spec,params.batch,params.context,params.capacity,grid,priors,err/100,50)
        fixed=fixed_factory(candidate.routes,grid)
        rows_in_horizon=[r for r in validation if r["step"]<steps]
        ev=event_tuple(rows_in_horizon)
        for make,key in ((original,"device_base_ns"),(fixed,"device_guarded_ns")):
            placements=dispatch(make(),ev,True)
            total=sum(r["common_ticks"]+(r["actual_ticks"] if device=="pim" else r["gpu_ticks"])
                      for r,(device,_) in zip(rows_in_horizon,placements,strict=True))
            assert abs(total*1e9/hw.tick_hz-item[key])<1e-5
        record,individual=benchmark(f"{name},R{steps},bias={err}%",original,fixed,ev,
                                    item["device_base_ns"],item["device_guarded_ns"],7181)
        results.append(record)
        samples.extend(individual)
    return results,samples


def closed_measurements(pressure,cases,parts,hw):
    _,cal,meta,_=parts["gpt2-b1-c128"]
    lookup={(r["case"],r["steps"]):r for r in pressure}
    results=[]
    samples=[]
    for (case,steps),(config,decision,raw0,raw1) in cases.items():
        _,grid,_=get_setup(hw,SimpleNamespace(**meta),cal,steps,config["gpu_penalties"])
        gpu_routes=dict.fromkeys(decision.routes,"gpu")
        original=fixed_factory(gpu_routes,grid)
        guarded=fixed_factory(decision.routes,grid)
        # Static on both sides, with the same dispatcher implementation.
        ev=event_tuple(raw1)
        for make,raw in ((original,raw0),(guarded,raw1)):
            assert [route for route,_ in dispatch(make(),ev,True)]==[r["device"] for r in raw]
        view=lookup[case,steps]
        record,individual=benchmark(f"{case},R{steps}",original,guarded,ev,
                                    view["device_base_ns"],view["device_guarded_ns"],3242)
        results.append(record)
        samples.extend(individual)
    return results,samples


def main():
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    native_table,parts=native(hw)
    pressure,controls=closed_loop(hw,parts["gpt2-b1-c128"])
    local,raw0=native_measurements(native_table,parts,hw)
    physical,raw1=closed_measurements(pressure,controls,parts,hw)
    output=Path("verified")
    save_csv(output/"native-control.csv",local)
    save_csv(output/"closed-loop-control.csv",physical)
    save_csv(output/"control-pairs.csv",raw0+raw1)
    for group,rows in (("native",local),("closed-loop",physical)):
        print(group,"cases",len(rows))
        print("P50 range",min(r["speedup_p50"] for r in rows),max(r["speedup_p50"] for r in rows))
        print("worst observed ratio",min(r["speedup_min"] for r in rows))
        print("max P90 control difference ns",max(r["extra_control_p90_ns"] for r in rows))
        print("max observed control difference ns",max(r["extra_control_max_ns"] for r in rows))
        print("sampled slower count",sum(r["slower_pair_count"] for r in rows),
              "extra control above reserve count",sum(r["exceeds_50us_count"] for r in rows))
        print("best",max(rows,key=lambda r:r["speedup_p50"]))


if __name__=="__main__":
    main()
