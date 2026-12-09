#!/usr/bin/env python3
"""Reconcile the verified live decode arms and the mechanism-specific native probes."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np

from run_atu_stream_probe import ROOT, digest, read_json, write_json


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def gpu_prefix(source, steps):
    result = read_json(source/"result.json")
    ticks = sum(int(x["duration_ticks"]) for x in records(source/"tokens.csv")[:steps])
    return dict(path=str(source), steps=steps, tick_hz=result["timing"]["tick_hz"],
                decode_ticks=ticks, init_ticks=0, prefill_ticks=result["timing"]["start_tick"],
                batch=result["batch"], pim_checks=0)


def live(path):
    status = read_json(path/"execution.json")
    if status["exit_code"]:
        raise ValueError(f"Completed with error: {path}")
    result = read_json(path/"result.json")
    phases = [r for r in records(path/"operators.csv") if r["phase"]=="decode"]
    categories = Counter()
    for row in phases:
        categories[row["category"]] += int(row["duration_ticks"])
    timing = result["timing"]
    if sum(categories.values()) != timing["simulated_ticks"]:
        raise ValueError(f"Decode intervals do not close: {path}")
    m = read_json(path/"manifest.json")
    independent = sum(row["category"]=="pim_compute" and row["name"].endswith(".kernel") for row in phases)
    if result["pim_reference_checks"] != independent:
        raise ValueError("Native PIM call count and independent numeric checks differ")
    return dict(path=str(path),steps=m["workload"]["output_length"],batch=m["workload"]["batch"],
                tick_hz=timing["tick_hz"],decode_ticks=timing["simulated_ticks"],
                init_ticks=result["init_ticks"],prefill_ticks=result["prefill_ticks"],
                pim_checks=independent, exclusive_categories=dict(categories), feedback=result.get("feedback"),
                placement=dict(Counter(value for opts in result["placement"]["plan"].values()
                                       for value in opts.values())),
                receipts={name:digest(path/name) for name in ("manifest.json","execution.json",
                            "result.json","operators.csv","numerical.npz")})


def compare(left, right, steps):
    mismatched = []
    with np.load(left/"numerical.npz",allow_pickle=False) as a, \
         np.load(right/"numerical.npz",allow_pickle=False) as b:
        for key in ("prompt","tokens","logits","hidden","k","v"):
            x,y=a[key],b[key]
            if key in ("tokens","logits","hidden"):
                x,y=x[:steps],y[:steps]
            elif key in ("k","v"):
                n=a["prompt"].shape[-1]+steps-1
                x,y=x[...,:n,:],y[...,:n,:]
            if x.shape!=y.shape or x.tobytes()!=y.tobytes():
                mismatched.append(key)
        token_agreement = np.count_nonzero(a["tokens"][:steps] == b["tokens"][:steps])
    return dict(bitwise_all=not mismatched, arrays_differ=mismatched, greedy_tokens_equal=int(token_agreement))


def ingress(path):
    proof = read_json(path/"validation.json")
    if not proof["bitwise_native_selected"]:
        raise ValueError("Unvalidated native ingress")
    rows = records(path/"phases.csv")
    sites = sorted({(int(r["context"]),r["operator"]) for r in rows})
    table={}
    for ctx,name in sites:
        stages = {r["case"]:int(r["ingress_ready_ticks"]) for r in rows
                  if (int(r["context"]),r["operator"])==(ctx,name)}
        direct=stages["direct-active"]
        table[f"{ctx}:{name}"]={k:round(v/direct,9) for k,v in stages.items() if k.endswith("-active")}
    return table


def c_copy(study, older):
    physical = read_json(study/"c-native-copy/validation.json")
    fixture = read_json(older/"analysis-linked/migration.json")
    effect = read_json(older/"analysis-linked/verified-effects.json")
    p = fixture["parameters"]
    hw = read_json(ROOT/"configs/hardware/gpu_trace_iccd_1000.json")
    cycle=hw["pim"]["cycle_ticks"]
    hz=hw["tick_hz"]
    bw=hw["gpu"]["gpu_pim_bandwidth_GBs"]*1e9*p["copy_bandwidth_efficiency"]
    proxy=0
    for row in fixture["by_step"]:
        work=row["work"]
        for resource,other in (("migration_read_bytes","read_first_latency_cycles"),
                               ("migration_write_bytes","write_first_latency_cycles")):
            size = work.get(resource,0)
            if size:
                proxy+=p[other]*cycle+math.ceil(size/bw*hz)
    native_ticks=physical["copy_cycles"]*cycle
    revised_us=effect["c_delta_us"]+(native_ticks-proxy)/hz*1e6
    denominator=effect["fixed_decode_ms"]["fixed_A"]*1000
    return dict(native_copy_us=physical["copy_us"], replaced_read_write_proxy_us=proxy/hz*1e6,
                updated_serial_fixture_overhead_us=revised_us,
                updated_serial_fixture_overhead_percent=revised_us/denominator*100,
                baseline_layer_decode_us=denominator,
                formal_layout="unavailable",
                scope="Keep existing same-bank copy/foreground mirror correctness and control costs. "
                      "Replace read/write data service only with idle native copy cycles. "
                      "Timing remains an exploratory serialized fixture.")


def attention_overlap_sensitivity(path, steps, total_ticks):
    # Only reweight architectural GPU attention and compact reduction. The
    # native PIM service, routing, and every other recorded operation are fixed.
    targets={"attention_scores","attention_values","as.reduce","av.reduce"}
    saved=0
    for row in records(path/"operators.csv"):
        if (row["phase"]=="decode" and int(row["token"])<steps and
                row["name"] in targets and row.get("lower_ticks")):
            saved+=int(row["duration_ticks"])-int(row["lower_ticks"])
    if saved < 0 or saved > total_ticks:
        raise ValueError("Invalid fixed-route overlap sensitivity")
    return total_ticks-saved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    study=args.study.resolve()
    old=ROOT/"results/ablation-paired-20261117"
    source512=next((old/"gpu-trace").glob("*-gpu_only-*"))
    source768=next((study/"gpu-longer").glob("*-gpu_only-*"))
    residents=(
        ("paise-auto-s512","paise-auto-s512-o16"),
        ("paise-auto-s768","paise-auto-s768-o16"),
        ("atu-auto-s768","atu-auto-s768-o16"),
        ("atu-algorithm1-s768","atu-b5-live-s768-o16-w8"),
    )
    forward=study/"atu-forward-live-s768-o16"
    if (forward/"result.json").is_file():
        residents += (("atu-forward-s768",forward.name),)
    groups={"gpu-s512":gpu_prefix(source512,16),"gpu-s768":gpu_prefix(source768,16)}
    groups.update({label:live(study/name) for label,name in residents})
    numerical={
        "s512_gpu_vs_paise": compare(source512,study/"paise-auto-s512-o16",16),
        "s768_gpu_vs_paise": compare(source768,study/"paise-auto-s768-o16",16),
        "s768_dla_vs_atu": compare(study/"paise-auto-s768-o16",study/"atu-auto-s768-o16",16),
        "s768_atu_vs_feedback": compare(study/"atu-auto-s768-o16",study/"atu-b5-live-s768-o16-w8",16)}
    if "atu-forward-s768" in groups:
        numerical["s768_atu_vs_forward"]=compare(study/"atu-auto-s768-o16",forward,16)
        if not numerical["s768_atu_vs_forward"]["bitwise_all"]:
            raise ValueError("Template forwarding changed the matched model output")
    if not numerical["s512_gpu_vs_paise"]["bitwise_all"] or not numerical["s768_dla_vs_atu"]["bitwise_all"]:
        raise ValueError("Matched-route control failed its numeric audit")
    for row in groups.values():
        s=row["decode_ticks"]/row["tick_hz"]
        row["decode_ms"]=s*1e3
        row["step_us"]=s/row["steps"]*1e6
        row["per_output_token_us"]=s/(row["batch"]*row["steps"])*1e6
        row["throughput_tokens_per_s"]=row["batch"]*row["steps"]/s
        row["including_prefill_and_init_ms"]= (
            row["prefill_ticks"]+row["init_ticks"]+row["decode_ticks"])/row["tick_hz"]*1e3

    def paired(base,test):
        x,y=groups[base],groups[test]
        if any(x[k]!=y[k] for k in ("tick_hz","steps","batch")):
            raise ValueError("A timing denominator differs")
        return dict(base=base,test=test,speedup=x["decode_ticks"]/y["decode_ticks"],
                    latency_reduction_percent=(1-y["decode_ticks"]/x["decode_ticks"])*100)
    comparisons=[paired(x,y) for x,y in (
        ("gpu-s512","paise-auto-s512"),("gpu-s768","paise-auto-s768"),
        ("paise-auto-s768","atu-auto-s768"),
        ("atu-auto-s768","atu-algorithm1-s768"),
        ("paise-auto-s768","atu-algorithm1-s768"))]
    if "atu-forward-s768" in groups:
        comparisons+= [paired("paise-auto-s768","atu-forward-s768"),
                       paired("atu-auto-s768","atu-forward-s768")]
    overlap={}
    for label,row in groups.items():
        lower=attention_overlap_sensitivity(Path(row["path"]),row["steps"],row["decode_ticks"])
        overlap[label]=lower/row["tick_hz"]*1000
    feedback=records(study/"atu-b5-live-s768-o16-w8/feedback.csv")
    if not feedback or not all(float(r["eta_before"])>0 and float(r["eta_after"])>0 for r in feedback):
        raise ValueError("Nonpositive or missing feedback state")
    a=groups["atu-algorithm1-s768"]["feedback"]
    if len(feedback)!=a["decisions"] or not a["updates"]:
        raise ValueError("No actual completed feedback window")
    b={
        "algorithm1_live":a,
        "eta_after_range":[min(float(r["eta_after"]) for r in feedback),
                           max(float(r["eta_after"]) for r in feedback)],
        "prose_sign_changes_checked":sum(
            (float(r["eta_before"])*float(r["static_incentive_ticks"])>0)!=
            (float(r["static_incentive_ticks"])>0) for r in feedback),
        "prose_dispatch_matches_live_algorithm1":all(
            (float(r["eta_before"])*float(r["static_incentive_ticks"])>0)==(r["resource"]=="pim")
            for r in feedback),
        "largest_absolute_correction_ticks":max(
            abs(float(r["predicted_pim_ticks"])*(float(r["eta_before"])-1)) for r in feedback),
        "smallest_static_incentive_ticks":min(float(r["static_incentive_ticks"]) for r in feedback),
        "prose_scope":"Positive-eta sign check on the same natural PIM place-and-measure trace.",
    }
    summary=dict(groups=groups,comparisons=comparisons,numerical=numerical,
                 fixed_route_gpu_attention_overlap_ms=overlap,
                 overlap_scope="GPU attention/reduction use max(memory, vectors). "
                               "Native schedule and call service are held fixed; not another simulated decode.",
                 feedback=b,ingress_normalized=ingress(study/"forwarding-s512"),
                 c_fixture=c_copy(study,old),
                 reproduction_status=dict(original_fig6_exact=False, fig7_reported_speedup=False,
                    fig8_exact=False, fig9_formal_layout=False))
    fig8=study/"fig8-counterparts/fig8-counterparts.csv"
    if fig8.is_file():
        summary["fig8_counterparts"]=records(fig8)
    for label,name in (("native_c_window","verified-c.json"),("native_c_live_prefix","verified-c-live-prefix.json")):
        path=study/name
        if path.is_file():
            summary[label]=read_json(path)
    write_json(args.output,summary)
    print(args.output)


if __name__=="__main__":
    main()
