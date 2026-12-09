"""Audit the scheduling opportunity and exercise fixed routes across a phase change."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
from types import SimpleNamespace

ROOT=Path("/home/lizr/projects/PAISE")
BASE=ROOT/"results/scheduling-live-20261120"
RANGE=ROOT/"results/scheduling-range-20261121"
GUARD=ROOT/"results/scheduling-ema-floor-20261121"
sys.path.insert(0,str(BASE))
from evaluate import Hardware, OPS, Policy, SPECS, get_setup, gpu_ticks, penalty_targets, rows_at, save_csv
from history_grid import leave_out_batch

SHAPES=("gpt2-b1-c128","llama-b1-c128","gpt2-b16-c512-short")


def csv_at(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ticks(ms, hw):
    return round(float(ms)*hw.tick_hz/1000)


def task_paths(rows):
    streams=defaultdict(list)
    for step,layer,op,g,p in rows:
        streams[layer,op].append((g,p))
    ideal=sum(min(g,p) for _,_,_,g,p in rows)
    fixed=sum(min(sum(g for g,p in seq),sum(p for g,p in seq)) for seq in streams.values())
    first=sum(sum(p if seq[0][1]<seq[0][0] else g for g,p in seq)
              for seq in streams.values())
    return ideal,fixed,first


def audit_normal(name, model, batch, context, capacity, horizon, common, events, baseline, controller, scope):
    ideal,fixed,first=task_paths(events)
    oracle=common+ideal
    assert oracle==baseline["oracle"]
    assert min(baseline["paise"],baseline["ema"],common+fixed,common+first)>=oracle
    source=[]
    selected_ticks=common
    for step,layer,op,g,p in events:
        p0=controller.prediction[layer,op]*g
        device,_=controller.choose(layer,op,step,g)
        observed=p if device=="pim" else g
        controller.observe(layer,op,step,device,observed,g)
        source.append((layer*len(OPS)+tuple(OPS).index(op),g,p,p0,int(device=="pim")))
        selected_ticks+=observed
    assert selected_ticks==baseline["ema"],name
    result=dict(workload=name,model=model,batch=batch,context=context,capacity=capacity,steps=horizon,
                scope=scope,calls=len(events),pim_calls=sum(e[-1] for e in source),common_ticks=common,
                paise_ticks=baseline["paise"],ema_ticks=baseline["ema"],oracle_ticks=oracle,
                first_step_fixed_ticks=common+first,best_fixed_ticks=common+fixed,
                time_saved_by_per_call_vs_best_fixed_ticks=fixed-ideal,
                paise_gap_ticks=baseline["paise"]-oracle,ema_gap_ticks=baseline["ema"]-oracle,
                oracle_vs_paise=baseline["paise"]/oracle,oracle_vs_ema=baseline["ema"]/oracle,
                static_capacity_vs_oracle=(common+fixed)/oracle)
    return result, source


def archive(hw):
    raw=json.loads((ROOT/"results/scheduling-multilayer-replay-20261120/inputs.json").read_text())["cases"]
    baseline=csv_at(BASE/"archive-grid/summary.csv")
    for case in raw:
        spec=SPECS[case["model"]]
        assert case["tick_hz"]==hw.tick_hz and case["layers"]==spec.layers
        for s in case["steps"]:
            s["p"]={(layer,op):sum(arms[i]) for layer,arms in enumerate(s["pim"]) for i,op in enumerate(OPS)}
            s["g"]={op:gpu_ticks(hw,case["batch"],spec,s["c"],op) for op in OPS}
            assert sum(s["p"].values())+s["other"]+s["kv"]+s["softmax"]==s["ticks"]
    for case in raw:
        name=case["id"]
        s=case["steps"]
        spec=SPECS[case["model"]]
        context=case["input_length"]
        horizon=len(s)
        batch=case["batch"]
        cap=case["kv_capacity"]
        peers=[x for x in raw if x["model"]==case["model"] and
               x["input_length"]==context and x["batch"]!=batch]
        keys=s[0]["p"]
        priors={key:leave_out_batch(case,peers,key) for key in keys}
        grid={op:[x["g"][op] for x in s] for op in OPS}
        original=Policy("paper_ema",hw,spec,batch,context,cap,grid,priors,0.,50)
        choices=[(step,layer,op,x["g"][op],p)
                 for step,x in enumerate(s) for (layer,op),p in x["p"].items()]
        old={r["policy"]:ticks(r["decode_ms"],hw) for r in baseline if r["case"]==name and float(r["bias"])==0.}
        yield audit_normal(name,case["model"],batch,context,cap,horizon,
                          sum(x["other"]+x["kv"]+x["softmax"] for x in s),choices,
                          dict(paise=old["paise"],ema=old["paper_ema"],oracle=old["oracle"]),
                          original,"full_decode_replay")


def fresh(hw):
    sweep=csv_at(RANGE/"initial-estimate-sweep.csv")
    for name in SHAPES:
        path=BASE/name
        v=json.loads((path/"validation.json").read_text())
        c=json.loads((path/"calibration.json").read_text())
        assert v["status"]==c["status"]=="passed" and v["input_sha256"]!=c["input_sha256"]
        context,cap,steps,batch=v["context"],v["capacity"],v["steps"],v["batch"]
        val,cal=(rows_at(path/f"{label}.csv") for label in ("validation","calibration"))
        assert len(val)==2*steps*v["layers"] and sum(e["common_ticks"]+e["actual_ticks"] for e in val)==v["device_ticks"]
        no_wait=dict.fromkeys(OPS,0)
        args=SimpleNamespace(**v)
        spec,grid,prior=get_setup(hw,args,cal,steps,no_wait)
        ctl=Policy("paper_ema",hw,spec,batch,context,cap,grid,prior,0.,50)
        old=next(r for r in sweep if r["workload"]==name and r["steps"]==str(steps)
                 and r["initial_pim_error_percent"]=="0")
        events=[(r["step"],r["layer"],r["operator"],r["gpu_ticks"],r["actual_ticks"]) for r in val]
        yield audit_normal(name,v["model"],batch,context,cap,steps,sum(r["common_ticks"] for r in val),
                          events,dict(paise=ticks(old["paise_device_ms"],hw),
                                      ema=ticks(old["paper_ema_device_ms"],hw),
                                      oracle=ticks(old["oracle_device_ms"],hw)),
                          ctl,"resident_attention_replay")


def extremes(hw):
    s=csv_at(RANGE/"initial-estimate-sweep.csv")
    new=csv_at(GUARD/"selected/native.csv")
    found=[]
    for name,bias,r in (("gpt2-b1-c128",-99,32),("llama-b1-c128",-99,32),
                       ("gpt2-b16-c512-short",45,4),("gpt2-b16-c512-short",80,4)):
        predicate=lambda x:x["workload"]==name and int(x["steps"])==r and int(x["initial_pim_error_percent"])==bias
        old=next(x for x in s if predicate(x))
        recovered=next(x for x in new if predicate(x))
        a,b,c=(float(old[k+"_device_ms"]) for k in ("paise","paper_ema","gate"))
        out=dict(workload=name,steps=r,bias_percent=bias,paise_ms=a,ema_ms=b,calibrated_ms=c,
                 paise_ms_regret=a-float(old["oracle_device_ms"]),
                 ema_ms_regret=b-float(old["oracle_device_ms"]),
                 calibrated_vs_ema=b/c,calibrated_vs_paise=a/c,
                 cached_with_typical_control_vs_paper_ema=float(recovered["speedup_with_control_reserve"]))
        found.append(out)
    return found


def two_phase(hw):
    for label in SHAPES[:2]:
        folder=BASE/label
        val=json.loads((folder/"validation.json").read_text())
        assert val["steps"]==32 and not val["growth"]
        actual,cal=(rows_at(folder/f"{part}.csv") for part in ("validation","calibration"))
        args=SimpleNamespace(**val)
        common=sum(row["common_ticks"] for row in actual)
        for fraction in (.93,.75):
            add=penalty_targets(args,cal,fraction,"AS")["AS"]
            for hot in (4,8,16,24):
                # Execute normally for 8 steps, apply the modeled additional wait,
                # and then remove it. Only the modeled GPU AS path changes.
                pairs=[(r["step"],r["layer"],r["operator"],
                       r["gpu_ticks"]+(add if r["operator"]=="AS" and 8<=r["step"]<8+hot else 0),
                       r["actual_ticks"]) for r in actual]
                ideal,fixed,first=task_paths(pairs)
                g0=common+sum(g for _,_,_,g,_ in pairs)
                oracle=common+ideal
                assert g0==common+first and ideal<=fixed<=g0-common
                hot_as=[(g,p) for step,_,op,g,p in pairs if op=="AS" and 8<=step<8+hot]
                outside_as=[(g,p) for step,_,op,g,p in pairs if op=="AS" and not 8<=step<8+hot]
                assert not any(p<g for g,p in outside_as)
                unit=1000/hw.tick_hz
                yield dict(workload=label,steps=32,hot_steps=hot,target_hot_pim_over_gpu=fraction,
                           added_gpu_as_wait_ns=add*1e9/hw.tick_hz,
                           hot_as_pim_faster=sum(p<g for g,p in hot_as),hot_as_total=len(hot_as),
                           fixed_cold_gpu_rank_ms=g0*unit,perfect_fixed_rank_ms=(common+fixed)*unit,
                           per_call_oracle_ms=oracle*unit,ceiling_vs_cold_static_or_ema=g0/oracle,
                           ceiling_vs_best_fixed=(common+fixed)/oracle,
                           ceiling_gap_vs_best_fixed_us=(fixed-ideal)*1e6/hw.tick_hz)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    normals, controls=map(list,zip(*list(archive(hw))+list(fresh(hw)),strict=True))
    assert len(normals)==10
    assert sum(r["paise_gap_ticks"]>0 for r in normals)==sum(r["ema_gap_ticks"]>0 for r in normals)==1
    hot=list(two_phase(hw))
    labels=extremes(hw)
    save_csv(args.output/"normal.csv",normals)
    save_csv(args.output/"extremes.csv",labels)
    save_csv(args.output/"load-transition.csv",hot)
    encoding=1e9/hw.tick_hz
    with (args.output/"control-events.txt").open("x") as sink:
        for row,ev in zip(normals,controls,strict=True):
            print(row["workload"],len(ev),max(e[0] for e in ev)+1,row["ema_ticks"]*encoding,file=sink)
            for item in ev:
                print(*item,file=sink)
    for r in normals:
        print("normal",r["workload"],r["oracle_vs_ema"],r["time_saved_by_per_call_vs_best_fixed_ticks"]*encoding/1000)
    for r in labels:
        print("extreme",r)
    for r in hot:
        if r["target_hot_pim_over_gpu"]==.75 and r["hot_steps"] in (8,16,24):
            print("load change (replay)",r)


if __name__=="__main__":
    main()
