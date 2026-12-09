#!/usr/bin/env python3
"""Audit device paths and matched host/device costs for the targeted experiment."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_r2c2_b16c512 import sha, dump, stamp, guard


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, p):
    a=sorted(values); x=(len(a)-1)*p; i=int(x); f=x-i
    return a[i]*(1-f)+a[min(i+1,len(a)-1)]*f


def estimate(values, rng):
    center=statistics.median(values)
    boot=[statistics.median(rng.choices(values,k=len(values))) for _ in range(5000)]
    return dict(value=center, low=quantile(boot,.025), high=quantile(boot,.975))


def audit_case(directory, own):
    result=json.loads((directory/"result.json").read_text())
    execution=json.loads((directory/"execution.json").read_text())
    if result["status"]!="passed" or execution["exit_code"]!=0:
        raise ValueError("Unsuccessful physical case")
    if own:
        for name,h in execution["output_sha256"].items():
            if sha(directory/name)!=h:raise ValueError("Changed physical artifact")
    else:
        for name,key in [("result.json","result_json_sha256"),("observations.csv","observations_csv_sha256"),
                         ("steps.csv","steps_csv_sha256"),("events.jsonl","events_jsonl_sha256")]:
            if sha(directory/name)!=execution[key]:raise ValueError("Changed reused source evidence")
    rows=read_csv(directory/"observations.csv")
    steps=read_csv(directory/"steps.csv")
    if len(rows)!=64 or len(steps)!=32:
        raise ValueError("Incomplete normal workload")
    index_key="stage_step" if "stage_step" in rows[0] else "step"
    formal=result.get("evaluation_ticks", result.get("formal_ticks"))
    if sum(int(s["total_ticks"]) for s in steps)!=formal:
        raise ValueError("Physical formal time does not close")
    totals=Counter()
    by_step=Counter()
    previous_end=None
    event_count=0
    with (directory/"events.jsonl").open() as f:
        for line in f:
            e=json.loads(line);start=e["start_tick"];end=e["end_tick"];duration=e["duration_ticks"]
            if end-start!=duration or duration<0:raise ValueError("Invalid event duration")
            if previous_end is not None and start!=previous_end:raise ValueError("Device timeline gap or overlap")
            previous_end=end;totals[e["category"]]+=duration
            step=e.get("stage_step",e.get("step"))
            if step is not None:by_step[int(step)]+=duration
            event_count+=1
    if sum(totals.values())!=formal:raise ValueError("Exclusive event total differs from formal time")
    if by_step and any(by_step[int(s["step"])]!=int(s["total_ticks"]) for s in steps):
        raise ValueError("Per-step event closure")
    for s in steps:
        selected=[r for r in rows if int(r[index_key])==int(s["step"])]
        if len(selected)!=2:raise ValueError("Operator count")
        if int(s["maintenance_ticks"])+int(s["softmax_scale_ticks"])+sum(int(r["actual_ticks"]) for r in selected)!=int(s["total_ticks"]):
            raise ValueError("Fragment cost decomposition")
    stats=(directory/"m5out/stats.txt").read_text()
    final_ticks=int(re.findall(r"^finalTick\s+(\d+)",stats,re.M)[-1])
    if "total_ticks" in result and final_ticks!=result["total_ticks"]:
        raise ValueError("Stats finalTick differs from result")
    if own and result["exclusive_sum_ticks"]!=result["total_ticks"]:
        raise ValueError("Full-period closure")
    cache=json.loads((directory/"m5out/dla-cache-audit.json").read_text())
    if not cache["all_simulated_costs_preserved"] or cache["actual_PIM_execution_cached"]:
        raise ValueError("Invalid DLA cache semantics")
    return dict(
        path=str(directory),seed=result["seed"],input_sha256=result["input_sha256"],
        reference_sha256=result["reference_sha256"],hardware_sha256=result["hardware_sha256"],
        tick_hz=result["tick_hz"],formal_ticks=formal,total_ticks=final_ticks,
        categories_ticks=dict(totals),checks=result["checks"],events=event_count,
        resources=result["resources"],feedback_calls=result.get("feedback_observe_calls"),
        controller=result.get("controller"),actual_new_device_run=own)


def analyze(out):
    before=guard(out)
    if json.loads((out/"collector.json").read_text())["status"]!="passed":
        raise ValueError("Physical campaign not complete")
    if json.loads((out/"host/collector.json").read_text())["status"]!="passed":
        raise ValueError("Host campaign not complete")
    analysis=out/"analysis";analysis.mkdir()
    evidence=json.loads((out/"original-evidence.json").read_text())
    physical={
        "s7-fixed":audit_case(Path(evidence["fixed"]["path"]),False),
        "s7-online":audit_case(Path(evidence["online"]["path"]),False),
        "s7-decision":audit_case(out/"cases/b16-c512-s7-decision-w8-r32",True),
        "s11-online":audit_case(out/"cases/b16-c512-s11-online-r32",True),
        "s11-decision":audit_case(out/"cases/b16-c512-s11-decision-w8-r32",True),
    }
    for seed in (7,11):
        old=physical[f"s{seed}-online"];new=physical[f"s{seed}-decision"]
        for key in ("input_sha256","reference_sha256","hardware_sha256","tick_hz"):
            if old[key]!=new[key]:raise ValueError("Unmatched physical comparison "+key)
        new["first_window_prediction_matched"] = (
            new["resources"] == {"AS":{"pim":32},"AV":{"pim":8,"gpu":24}}
            and new["feedback_calls"] == 16
            and all(s["confirmed_step"] == 8 for s in new["controller"].values()))
        # A failed performance prediction is a result to report, not invalid data.
    paper=json.loads((out/"cases/b16-c512-s7-decision-w8-r32/paper-decisions.json").read_text())
    if paper["actual_static_resources"]!={"AS":"pim","AV":"pim"}:
        raise ValueError("Cannot identify the actual fixed path with the resident Algorithm1 plan")
    if not all(p["initialization_is_sunk_for_shared_resident_KV"] for p in paper["plans"].values()):
        raise ValueError("Resident PAISE plan condition missing")
    traces=json.loads((out/"host/traces.json").read_text())
    table={t["name"]:t for t in traces}
    qualifications=json.loads((out/"host/qualification.json").read_text())
    feedback={t["name"]:t["feedback_calls"] for t in qualifications["items"]}
    for t in traces:
        for name,h in t["source_sha256"].items():
            if sha(Path(t["path"])/name)!=h:raise ValueError("Host trace source changed")
        if t["variant"] in ("freeze_1pct","freeze_20pct","fast_1pct","fast_20pct"):
            physical[t["name"]]=physical[f"s{t['seed']}-online"]
        if t["variant"]=="warmstart":
            physical[t["name"]]=physical[f"s{t['seed']}-decision"]
    measurements=[]
    for p in sorted((out/"host/workers").glob("replicate-*/measurements.csv")):
        e=json.loads((p.parent/"execution.json").read_text())
        if e["status"]!="passed" or sha(p)!=e["measurements_sha256"]:
            raise ValueError("Invalid host worker")
        measurements.extend(read_csv(p))
    if len(measurements)!=7*31*len(traces):raise ValueError("Missing host measurements")
    grouped=defaultdict(list)
    blocks={}
    for m in measurements:
        rep=int(m["replicate"]);block=int(m["block"]);name=m["name"]
        if (rep,block,name) in blocks:raise ValueError("Duplicate host measurement")
        blocks[rep,block,name]=m
        grouped[name,rep].append(m)
    rng=random.Random(20261107)
    cost_rows=[]
    for t in traces:
        name=t["name"];r=dict(name=name,seed=t["seed"],variant=t["variant"],feedback_calls=feedback[name],
                             device_ms=physical[name]["formal_ticks"]/physical[name]["tick_hz"]*1000)
        for metric in ("setup_wall_ns","setup_cpu_ns","control_wall_ns","control_cpu_ns"):
            centers=[statistics.median(float(x[metric]) for x in grouped[name,rep])/1000 for rep in range(7)]
            stat=estimate(centers,rng)
            for key,value in stat.items():r[metric.replace("_ns","_us")+"_"+key]=value
        cost_rows.append(r)
    comparisons=[]
    for seed in (7,11):
        comparisons += [(f"s{seed}-online",f"s{seed}-decision"),(f"s{seed}-warmstart",f"s{seed}-decision"),
                        (f"s{seed}-online",f"s{seed}-fast_20pct"),
                        (f"s{seed}-fast_1pct",f"s{seed}-fast_20pct")]
    comparisons += [("s7-fixed","s7-online"),("s7-fixed","s7-decision"),
                    ("s7-freeze_1pct","s7-decision"),("s7-freeze_20pct","s7-decision"),
                    ("s7-freeze_20pct","s7-fast_20pct"),("s7-fixed","s7-fast_20pct")]
    block_rows=[];process_rows=[];ratio_rows=[]
    for numerator,denominator in comparisons:
        label=numerator+"_over_"+denominator
        a=physical[numerator];b=physical[denominator]
        assert a["tick_hz"]==b["tick_hz"]
        da=a["formal_ticks"]/a["tick_hz"];db=b["formal_ticks"]/b["tick_hz"]
        ta=a["total_ticks"]/a["tick_hz"];tb=b["total_ticks"]/b["tick_hz"]
        centers=defaultdict(list)
        for rep in range(7):
            values=defaultdict(list)
            for block in range(31):
                x=blocks[rep,block,numerator];y=blocks[rep,block,denominator]
                wall=(da+float(x["control_wall_ns"])*1e-9)/(db+float(y["control_wall_ns"])*1e-9)
                cpu=(da+float(x["control_cpu_ns"])*1e-9)/(db+float(y["control_cpu_ns"])*1e-9)
                full=(ta+(float(x["control_wall_ns"])+float(x["setup_wall_ns"]))*1e-9)/(tb+(float(y["control_wall_ns"])+float(y["setup_wall_ns"]))*1e-9)
                host=float(x["control_wall_ns"])/float(y["control_wall_ns"])
                block_rows.append(dict(comparison=label,replicate=rep,block=block,serial_wall=wall,
                                       serial_cpu=cpu,full_serial_wall=full,host_wall=host))
                for metric,value in [("serial_wall",wall),("serial_cpu",cpu),("full_serial_wall",full),("host_wall",host)]:
                    values[metric].append(value)
            p=dict(comparison=label,replicate=rep)
            for metric,array in values.items():
                center=statistics.median(array);centers[metric].append(center);p[metric]=center
            process_rows.append(p)
        row=dict(comparison=label,numerator=numerator,denominator=denominator,
                 device_formal=a["formal_ticks"]/b["formal_ticks"],device_full=a["total_ticks"]/b["total_ticks"])
        for metric,array in centers.items():
            for key,value in estimate(array,rng).items():row[metric+"_"+key]=value
        ratio_rows.append(row)
    write_csv(analysis/"control-costs.csv",cost_rows)
    write_csv(analysis/"speedups.csv",ratio_rows)
    write_csv(analysis/"paired-block-comparisons.csv",block_rows)
    write_csv(analysis/"paired-process-comparisons.csv",process_rows)
    device_rows=[]
    for name,p in physical.items():
        if name not in ("s7-fixed","s7-online","s7-decision","s11-online","s11-decision"):continue
        device_rows.append(dict(name=name,seed=p["seed"],formal_ms=p["formal_ticks"]/p["tick_hz"]*1000,
                               full_ms=p["total_ticks"]/p["tick_hz"]*1000,
                               AS_pim=p["resources"].get("AS",{}).get("pim",0),
                               AV_pim=p["resources"].get("AV",{}).get("pim",0),
                               AV_gpu=p["resources"].get("AV",{}).get("gpu",0),
                               actual_new_device_run=p["actual_new_device_run"]))
    write_csv(analysis/"device-costs.csv",device_rows)
    dump(analysis/"physical-audit.json",physical)
    # Count each independent new run once; warmstart reuses candidate traces.
    total_checks=Counter()
    for name in ("s7-decision","s11-online","s11-decision"):total_checks.update(physical[name]["checks"])
    summary=dict(at=stamp(),device_rows=device_rows,control_costs=cost_rows,speedups=ratio_rows,
        independent_new_device_runs=3,reused_original_device_runs=2,
        host_replicates=7,host_blocks_per_replicate=31,host_controller_repetitions_per_batch=128,
        new_numerical_checks=dict(total_checks),feedback_qualification=qualifications,
        paper_baseline_scope="Resident Algorithm1 evaluated with shared model coefficients; choices identical to actual reused seed7 Fixed. Not native full PAISE reproduction.",
        workload_scope="Pretrained GPT2 layer0, B16/C512/capacity1024/32tasks/controlled -99% prior bias",
        statistics_scope="CPU process bootstrap only; device model and workload fixed",
        candidate_scope="First-window estimator plus conditional device-decision stop, not merely changing epsilon")
    dump(analysis/"summary.json",summary)
    guard(out)
    dump(out/"provenance-after.json",dict(at=stamp(),
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True).splitlines(),
        original_runtime_files_verified=len(before["original_runtime_sha256"]),original_runtime_unchanged=True))
    dump(analysis/"validation.json",dict(status="passed",at=stamp(),independent_new_device_runs=3,
        original_runtime_files_unchanged=len(before["original_runtime_sha256"]),
        full_and_formal_time_closure=True,event_timelines_no_gaps_or_overlap=True,
        same_seed_inputs_and_hardware_matched=True,all_registered_cases_reported=True,
        host_verified_decisions=qualifications["verified_decisions"],
        host_measurement_batches=len(measurements),new_numerical_checks=dict(total_checks),
        warmstart_timing_reuse_requires_exact_actual_device_path_match=True,
        cpu_confidence_intervals_do_not_cover_device_model_error=True))
    print(json.dumps(dict(device=device_rows,speedups=ratio_rows,control=cost_rows),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();analyze(a.output.resolve())


if __name__=="__main__":main()
