#!/usr/bin/env python3
"""Audit the additional B1 full-FC system point without changing measured data."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from analyze_active_reproduction import compare, gpu_prefix, live, records
from run_atu_stream_probe import digest

def analyze(study):
    paths={k:study/f"system-fc-{k}-b1-s512-o16" for k in ("dla","ptp")}
    manifests={k:json.loads((p/"manifest.json").read_text()) for k,p in paths.items()}
    baseline=manifests["dla"]
    for k,m in manifests.items():
        for name in ("workload","source","weights_sha256","output_path","fc_profile","files_sha256"):
            if m[name]!=baseline[name]:
                raise ValueError(f"Control {name} differs at {k}")
        for name,h in m["files_sha256"].items():
            if digest(Path(name))!=h:
                raise ValueError(f"Recorded source or input changed: {name}")
    if baseline["frontend"]!="dla" or baseline["feedback"]["rule"]!="static":
        raise ValueError("PAISE baseline switches differ")
    if manifests["ptp"]["frontend"]!="atu_forward" or manifests["ptp"]["feedback"]["rule"]!="algorithm1_subtract":
        raise ValueError("PTP provisional switches differ")
    if any(m["key_layout"]!="absent" for m in manifests.values()):
        raise ValueError("This FC-only point has no resident PIM KV")
    source=Path(baseline["source"])
    groups={"gpu":gpu_prefix(source,16)}
    for name,p in paths.items():
        result=json.loads((p/"result.json").read_text())
        row=live(p)
        if row["pim_checks"]!=384 or result["fc_initial_weight_checks"]!=24:
            raise ValueError("Not every FC invocation or initial weight was checked")
        if row["placement"]!={"pim":24,"gpu":48}:
            raise ValueError("Automatic placement changed")
        cursor=result["timing"]["start_tick"]
        phases=[r for r in records(p/"operators.csv") if r["phase"]=="decode"]
        for event in phases:
            if int(event["start_tick"])!=cursor or int(event["end_tick"])<cursor:
                raise ValueError("Foreground timeline has an overlap or gap")
            cursor=int(event["end_tick"])
        if cursor!=result["timing"]["end_tick"]:
            raise ValueError("Foreground timeline end differs")
        row["fc_initial_weight_checks"]=result["fc_initial_weight_checks"]
        row["native_calls_by_operator"]=dict(Counter(r["name"].split(".")[0] for r in phases
            if r["category"]=="pim_compute" and r["name"].endswith(".kernel")))
        row["native_service_ms_by_operator"]={
            op:sum(int(r["duration_ticks"]) for r in phases
                   if r["name"]==op+".kernel")/row["tick_hz"]*1e3
            for op in ("qkv","ffn_up")}
        row["per_call_path_us"]={}
        for op in ("qkv","ffn_up"):
            count=row["native_calls_by_operator"][op]
            path_ticks=sum(int(r["duration_ticks"]) for r in phases if r["name"].startswith(op+"."))
            row["per_call_path_us"][op]=path_ticks/row["tick_hz"]*1e6/count
        groups[name]=row
    gpu_events=[r for r in records(source/"operators.csv") if r["phase"]=="decode" and int(r["token"])<16]
    groups["gpu"]["per_call_path_us"]={}
    for op in ("qkv","ffn_up"):
        selected=[r for r in gpu_events if r["name"]==op]
        if len(selected)!=192: raise ValueError("GPU FC work count differs")
        groups["gpu"]["per_call_path_us"][op]=sum(int(r["duration_ticks"]) for r in selected)/groups["gpu"]["tick_hz"]*1e6/len(selected)
    for name,row in groups.items():
        seconds=row["decode_ticks"]/row["tick_hz"]
        row.update(decode_ms=seconds*1e3,step_us=seconds/row["steps"]*1e6,
                   per_output_token_us=seconds/(row["batch"]*row["steps"])*1e6,
                   throughput_tokens_per_s=row["batch"]*row["steps"]/seconds,
                   including_prefill_and_init_ms=(row["prefill_ticks"]+row["init_ticks"]+row["decode_ticks"])/row["tick_hz"]*1e3)
        p=source if name=="gpu" else paths[name]
        durations=np.asarray([int(r["duration_ticks"]) for r in records(p/"tokens.csv")[:16]])
        row["p99_step_us_higher"]=float(np.quantile(durations,.99,method="higher"))/row["tick_hz"]*1e6
        row["max_step_us"]=int(durations.max())/row["tick_hz"]*1e6
    native=compare(paths["dla"],paths["ptp"],16)
    if not native["bitwise_all"]:
        raise ValueError("The same-route native pair differs numerically")
    gpu_numeric=compare(source,paths["dla"],16)
    comparisons=[]
    for base,test in (("gpu","dla"),("gpu","ptp"),("dla","ptp")):
        x,y=groups[base],groups[test]
        if any(x[k]!=y[k] for k in ("tick_hz","steps","batch")):
            raise ValueError("Comparison denominator differs")
        speedup=x["decode_ticks"]/y["decode_ticks"]
        comparisons.append(dict(base=base,test=test,speedup=speedup,
            speedup_percent=(speedup-1)*100,latency_reduction_percent=(1-1/speedup)*100))
    precision=[]
    with np.load(source/"numerical.npz",allow_pickle=False) as gpu, np.load(paths["dla"]/"numerical.npz",allow_pickle=False) as pim:
        history_equal=True
        for i in range(16):
            a=gpu["logits"][i].astype(np.float64)
            b=pim["logits"][i].astype(np.float64)
            precision.append(dict(step=i,same_history=history_equal,
                greedy_token_equal=bool(np.array_equal(gpu["tokens"][i],pim["tokens"][i])),
                relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30)),
                max_abs=float(np.max(np.abs(a-b)))))
            history_equal=history_equal and precision[-1]["greedy_token_equal"]
    return dict(groups=groups,comparisons=comparisons,numerical_native_pair=native,
        numerical_gpu_vs_native=gpu_numeric,gpu_native_precision_by_step=precision,
        source_hashes_verified=len(baseline["files_sha256"]),
        b_formula="Provisional Algorithm-1 subtract; official choice deferred",
        c_scope="No resident PIM KV; C has no eligible migration in this additional FC point",
        scope="Full GPT2-small B1 S512 O16, identical pretrained weights and prefill checkpoint; all six candidates enter the static allocator. Native FP16 MAC plus FP32 fused reduction and bias; GPU architectural timing. Both native arms retain the same actual routing and all necessary work.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.study.resolve())
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    for row in result["comparisons"]:
        print(row)
if __name__=="__main__": main()
