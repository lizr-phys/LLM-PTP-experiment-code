"""Retest the eligible, already compiled placement tables without probe callbacks."""
import math
from pathlib import Path
import random
from statistics import median
from time import thread_time_ns

from protected import Hardware, HOST_RESERVE_NS, ROOT, closed_loop, native, save_csv

PAIRS = 102
BLOCK_SIZE = 4


def request_placements(table, keys):
    return tuple(table[key] for key in keys)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def main():
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    _,parts=native(hw)
    pressure,controls=closed_loop(hw,parts["gpt2-b1-c128"])
    outputs,samples=[],[]
    for (case,steps),(_,candidate,baseline,guarded) in controls.items():
        keys=tuple((r["layer"],r["operator"]) for r in baseline)
        static=dict.fromkeys(candidate.routes,"gpu")
        tables={False:static,True:candidate.routes}
        assert request_placements(static,keys)==tuple(r["device"] for r in baseline)
        assert request_placements(candidate.routes,keys)==tuple(r["device"] for r in guarded)
        costs=next(r for r in pressure if (r["case"],r["steps"])==(case,steps))
        trace=[]
        rng=random.Random(71843+steps)
        for pair in range(PAIRS):
            end={}
            pair_order=(False,True) if rng.getrandbits(1) else (True,False)
            for active in pair_order:
                table=tables[active]
                begin=thread_time_ns()
                for _ in range(BLOCK_SIZE):
                    request_placements(table,keys)
                end[active]=(thread_time_ns()-begin)/BLOCK_SIZE
            speed=(costs["device_base_ns"]+end[False])/(costs["device_guarded_ns"]+end[True])
            trace.append(dict(case=case,steps=steps,pair=pair,base_lookup_ns=end[False],
                              guarded_lookup_ns=end[True],extra_lookup_ns=end[True]-end[False],speedup=speed))
        extra=[r["extra_lookup_ns"] for r in trace]
        speeds=[r["speedup"] for r in trace]
        outputs.append(dict(case=case,steps=steps,pairs=len(trace),requests_per_pair=BLOCK_SIZE,
                            warm_profile=1,speedup_p50=median(speeds),speedup_p10=percentile(speeds,.1),
                            minimum_speedup=min(speeds),extra_control_p50_ns=median(extra),
                            extra_control_p90_ns=percentile(extra,.9),extra_control_max_ns=max(extra),
                            reserve_exceeded=sum(x>HOST_RESERVE_NS for x in extra),
                            slower_pairs=sum(x<1 for x in speeds)))
        samples.extend(trace)
    result=Path("confirmed")
    save_csv(result/"cached-control.csv",outputs)
    save_csv(result/"cached-control-pairs.csv",samples)
    for r in outputs:
        print(r)
    print("total paired blocks",len(samples),"slower",sum(r["slower_pairs"] for r in outputs),
          "over budget",sum(r["reserve_exceeded"] for r in outputs))
    if any(r["slower_pairs"] or r["reserve_exceeded"] for r in outputs):
        raise SystemExit("Cached table did not meet the empirical floor or the stated budget")


if __name__=="__main__":
    main()
