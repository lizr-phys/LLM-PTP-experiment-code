"""Additional conditions from previously measured all-layer decode timelines."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean,median
from time import thread_time_ns
from types import SimpleNamespace

from evaluate import (OPS,ROOT,Hardware,SPECS,Policy,gpu_ticks,one_sample_value,save_csv)

ARCHIVE=ROOT/"results/scheduling-multilayer-replay-20261120"


def leave_out_batch(target, peers, key):
    xs=[math.log2(c["batch"]) for c in peers]
    ys=[[math.log(s["p"][key]/s["g"][key[1]]) for s in c["steps"]] for c in peers]
    xbar,ybar=mean(xs),mean(mean(y) for y in ys)
    slope=sum((x-xbar)*(mean(y)-ybar) for x,y in zip(xs,ys,strict=True))/sum(
        (x-xbar)**2 for x in xs)
    location=ybar+slope*(math.log2(target["batch"])-xbar)
    values=tuple(math.exp(location+v-(ybar+slope*(x-xbar)))
                 for x,y in zip(xs,ys,strict=True) for v in y)
    deviations=[median(abs(math.exp(v)-median(math.exp(w) for w in y)) for v in y) for y in ys]
    return values,max(.003*median(values),1.4826*median(deviations))


def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    a=ap.parse_args()
    packet=json.loads((ARCHIVE/"inputs.json").read_text())
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    result=[]
    by_layer=[]
    cases=packet["cases"]
    for case in cases:
        spec=SPECS[case["model"]]
        assert spec.layers==case["layers"] and spec.heads==case["head_count"] and hw.tick_hz==case["tick_hz"]
        for s in case["steps"]:
            common=s["other"]+s["kv"]+s["softmax"]
            s["p"]={(layer,op):sum(row[i]) for layer,row in enumerate(s["pim"]) for i,op in enumerate(OPS)}
            s["g"]={op:gpu_ticks(hw,case["batch"],spec,s["c"],op) for op in OPS}
            assert common+sum(s["p"].values())==s["ticks"]
    for case in cases:
        spec=SPECS[case["model"]]
        steps=case["steps"]
        peers=[c for c in cases if c["model"]==case["model"] and
               c["input_length"]==case["input_length"] and c["batch"]!=case["batch"]]
        grid={op:[s["g"][op] for s in steps] for op in OPS}
        priors={(l,op):leave_out_batch(case,peers,(l,op)) for l in range(spec.layers) for op in OPS}
        common=sum(s["other"]+s["kv"]+s["softmax"] for s in steps)
        oracle=common+sum(min(p,s["g"][op]) for s in steps for (_,op),p in s["p"].items())
        for bias in (-.99,0.,.8):
            base=None
            for arm in ("paise","paper_ema","w8","static_prior","ema_prior","gate","gate_shared","oracle"):
                one_sample_value.cache_clear()
                ctl=None if arm=="oracle" else Policy(
                    arm,hw,spec,case["batch"],case["input_length"],case["kv_capacity"],grid,priors,bias,50)
                ticks=common
                actual=Counter()
                layer_rows=Counter()
                for i,s in enumerate(steps):
                    for (layer,op),p in s["p"].items():
                        g=s["g"][op]
                        device,probe=(("pim" if p<g else "gpu"),False) if ctl is None else ctl.choose(layer,op,i,g)
                        cost=p if device=="pim" else g
                        if ctl:
                            ctl.observe(layer,op,i,device,cost,g)
                        ticks+=cost
                        actual["forced_probes"]+=probe
                        actual[op+"_pim"]+=device=="pim"
                        actual["wrong"]+=cost>min(p,g)
                        layer_rows[layer,op,"regret"]+=cost-min(g,p)
                        layer_rows[layer,op,"pim_count"]+=device=="pim"
                if arm=="paise":
                    base=ticks
                assert ticks>=oracle and (arm!="oracle" or ticks==oracle)
                unit=1000/hw.tick_hz
                fields=dict(case=case["id"],model=case["model"],batch=case["batch"],
                            context=case["input_length"],layers=spec.layers,
                            capacity=case["kv_capacity"],steps=len(steps),bias=bias,policy=arm)
                result.append(dict(**fields,
                    **actual,decode_ms=ticks*unit,oracle_ms=oracle*unit,init_ms=case["init_ticks"]*unit,
                    vs_paise=base/ticks,paise_potential=base/oracle,
                    vs_paise_with_init=(base+case["init_ticks"])/(ticks+case["init_ticks"]),
                    paise_potential_with_init=(base+case["init_ticks"])/(oracle+case["init_ticks"]),
                    offline_prior_batches=",".join(str(c["batch"]) for c in peers)))
                for layer in range(spec.layers):
                    for op in OPS:
                        by_layer.append(dict(**fields,layer=layer,operator=op,
                            regret_ns=layer_rows[layer,op,"regret"]*1e9/hw.tick_hz,
                            pim_count=layer_rows[layer,op,"pim_count"]))
    a.output.mkdir(parents=True,exist_ok=False)
    save_csv(a.output/"summary.csv",result)
    save_csv(a.output/"by-layer.csv",by_layer)
    print(len(cases),sum(len(c["steps"])*c["layers"]*2 for c in cases),len(result),flush=True)


if __name__=="__main__":
    run()
