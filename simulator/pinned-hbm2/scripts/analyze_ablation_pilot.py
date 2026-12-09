#!/usr/bin/env python3
"""Verify and visualize conditional A/B resource results; never fill missing C bars."""
import argparse,csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
CATS=("gpu_compute","kv_update","dla","atu","fused_output","fused_merge","pim_compute","transfer","sync","scheduler")

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2)+"\n")
def csvout(path,rows):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def verify_case(directory,record,plan):
    r=read(directory/"result.json")
    if sha(directory/"result.json")!=record["result_sha256"]:raise ValueError("result hash drift")
    if sha(directory/"numerical.npz")!=record["numerical_sha256"]:raise ValueError("numeric hash drift")
    for key in ("input_length","output_length","pim_kv_capacity","weights_sha256","precision","seed"):
        if r[key]!=plan[key]:raise ValueError("case control mismatch: "+key)
    if r["new_live_PIM_execution"] or not r["full_AR_functional_graph"] or r["physical_C_remap"]:
        raise ValueError("evidence type is inconsistent")
    parts=Counter()
    with (directory/"operators.csv").open() as f:
        events=[e for e in csv.DictReader(f) if e["phase"]=="decode"]
    cursor=r["timing"]["start_tick"]
    for event in events:
        if int(event["start_tick"])!=cursor:raise ValueError("gap/overlap")
        cursor=int(event["end_tick"])
        parts[event["category"]]+=int(event["duration_ticks"])
    if cursor!=r["timing"]["end_tick"] or sum(parts.values())!=r["timing"]["simulated_ticks"]:
        raise ValueError("exclusive ticks do not close")
    if set(parts)-set(CATS):raise ValueError("unclassified category")
    if r["checks"]["kv_masked_and_logical"]!=384:raise ValueError("KV checks missing")
    hz=r["hardware"]["tick_hz"];T=r["timing"]["simulated_ticks"]/hz
    row=dict(batch=r["batch"],arm=r["arm"]["id"],A=r["arm"]["A"],B=r["arm"]["B"],C=False,
        decode_ms=T*1000,mean_step_ms=T*1000/r["output_length"],
        amortized_token_ms=T*1000/(r["batch"]*r["output_length"]),
        throughput_tokens_s=r["batch"]*r["output_length"]/T,
        PIM_calls=r["decisions"].get("pim",0),GPU_calls=r["decisions"].get("gpu",0),
        feedback_updates=r["feedback_updates"],initialization_ms=r["initialization_ticks"]/hz*1000,
        source=str(directory),new_live_PIM_execution=False)
    row.update({key+"_ms":parts[key]/hz*1000 for key in CATS})
    return r,row

def equality(first,second,names=("prompt","tokens","logits","hidden","k","v")):
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        return {n:bool(a[n].shape==b[n].shape and a[n].dtype==b[n].dtype and a[n].tobytes()==b[n].tobytes()) for n in names}

def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args()
    study=Path(a.study);plan=read(study/"plan.json");state=read(study/"study.json")
    supplementary=read(study/"supplementary-collector.json")
    if state["status"]!="AB_pilot_completed_C_pending" or len(state["cases"])!=8 :
        raise ValueError("do not analyze incomplete evidence")
    independent=read(study/"independent-reference/validation.json")
    cached=read(study/"cached-baseline-check/validation.json")
    if cached["status"]!="passed":raise ValueError("unmodified cached baseline did not pass")
    expected_jobs={"fixed_A":0,"fixed_software":0,"independent-reference":0 if independent["status"]=="passed" else 1}
    if {j["label"]:j["exit_code"] for j in supplementary["jobs"]}!=expected_jobs:
        raise ValueError("unexpected supplementary failure, do not conceal it")
    dense_by_batch={batch:all(c["passed"] for c in independent["checks"] if c["batch"]==batch)
                    for batch in plan["batches"]}
    # This renders qualified exploratory evidence; it does NOT turn a failed gate into a pass.
    out=study/"analysis";out.mkdir(exist_ok=False)
    rows=[];checks=[]
    for batch in plan["batches"]:
        for arm in plan["arms"]:
            key=f"b{batch}-{arm['id']}";record=state["cases"][key];directory=Path(record["out"])
            execution=read(record["execution"])
            if execution["exit_code"] or execution["termination_reason"]:raise ValueError("unsuccessful run")
            result,row=verify_case(directory,record,plan)
            row.update(dense_reference_gate="passed_selected_steps" if dense_by_batch[batch] else "FAILED_selected_steps",
                       cached_baseline_bitwise=True,sampling_argmax_timed=False,formal_E2E=False)
            rows.append(row)
        reference=Path(state["cases"][f"b{batch}-AB"]["out"])/"numerical.npz"
        for arm in plan["arms"]:
            other=Path(state["cases"][f"b{batch}-{arm['id']}"]["out"])/"numerical.npz"
            eq=equality(reference,other)
            if not all(eq.values()):raise ValueError("primary arm output differs")
            checks.append(dict(batch=batch,arm=arm["id"],all_tensors_bitwise_equal=True))
    diagnostic_plan=read(study/"fixed-pim-diagnostic/plan.json")
    diag=[]
    for label,record in supplementary["cases"].items():
        result,row=verify_case(Path(record["out"]),record,diagnostic_plan)
        if row["PIM_calls"]!=384 or row["GPU_calls"]:raise ValueError("A diagnostic inactive")
        diag.append(row)
    eq=equality(Path(supplementary["cases"]["fixed_A"]["out"])/"numerical.npz",
                Path(supplementary["cases"]["fixed_software"]["out"])/"numerical.npz")
    if not all(eq.values()):raise ValueError("A diagnostic changed arithmetic")
    # Match the first four FP16 steps against an actual historical PIM run.
    historical=read(Path(plan["service_model"]["path"]))["1"]["run"]
    with np.load(Path(historical)/"numerical.npz",allow_pickle=False) as old, np.load(
        Path(supplementary["cases"]["fixed_A"]["out"])/"numerical.npz",allow_pickle=False) as new:
        prefix={}
        for name in ("prompt","tokens","logits","hidden","k","v"):
            actual=(new[name][:4] if name in ("tokens","logits","hidden") else
                    new[name][...,:old[name].shape[-2],:] if name in ("k","v") else new[name])
            prefix[name]=bool(actual.shape==old[name].shape and actual.dtype==old[name].dtype and actual.tobytes()==old[name].tobytes())
    if not all(prefix.values()):raise ValueError("logical FP16 trajectory differs from historical real PIM prefix")
    csvout(out/"summary.csv",rows);csvout(out/"fixed-pim-diagnostic.csv",diag)
    effects=[]
    for batch in plan["batches"]:
        selected={row["arm"]:row for row in rows if row["batch"]==batch}
        base=selected["AB"]["decode_ms"]
        effects.append(dict(batch=batch,
            remove_A_latency_change_percent=(selected["minus_A"]["decode_ms"]/base-1)*100,
            remove_B_latency_change_percent=(selected["minus_B"]["decode_ms"]/base-1)*100,
            A_vs_software_latency_increase_percent=(base/selected["minus_A"]["decode_ms"]-1)*100,
            PIM_calls=selected["AB"]["PIM_calls"],feedback_updates=selected["AB"]["feedback_updates"],
            C_effect="not measured; no authorized target layout"))
    csvout(out/"conditional-effects.csv",effects)
    work=[]
    margins=[]
    for batch in plan["batches"]:
        for arm in plan["arms"]:
            directory=Path(state["cases"][f"b{batch}-{arm['id']}"]["out"])
            result=read(directory/"result.json")
            with (directory/"decisions.csv").open() as f:
                decisions=list(csv.DictReader(f))
            ratios=[float(d["predicted_pim_ticks"])/float(d["gpu_ticks"]) for d in decisions]
            margins.append(dict(batch=batch,arm=arm["id"],P0_over_G_min=min(ratios),
                P0_over_G_max=max(ratios),eta_min=min(float(d["eta_after"]) for d in decisions),
                eta_max=max(float(d["eta_after"]) for d in decisions),
                PIM_calls=result["decisions"].get("pim",0),feedback_updates=result["feedback_updates"]))
            w=dict(batch=batch,arm=arm["id"])
            w.update(result["atu_work"])
            w.update(result["atu_footprint"])
            work.append(w)
    # Heterogeneous work counters have zeros only when their work was not executed.
    keys=list(dict.fromkeys(k for r in work for k in r))
    csvout(out/"atu-work.csv",[{k:r.get(k,0) for k in keys} for r in work])
    csvout(out/"scheduler-activation.csv",margins)
    mpl=matplotlib
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","DejaVu Sans"],
        "font.size":8.2,"axes.labelsize":9,"axes.titlesize":9,"axes.linewidth":.7,
        "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,
        "legend.frameon":False})
    arms=["AB","minus_A","minus_B","software_static"]
    labels=["A+B","No A","No B","Software + static"]
    colors=["#587D9C","#A7ADB4","#87A7A0","#D1B993"]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.55),gridspec_kw={"width_ratios":[1.65,1]})
    ax=axes[0];x=np.arange(2);width=.18
    for i,(arm,label,color) in enumerate(zip(arms,labels,colors)):
        y=[next(r["decode_ms"] for r in rows if r["batch"]==batch and r["arm"]==arm) for batch in (1,4)]
        bars=ax.bar(x+(i-1.5)*width,y,width,label=label,color=color)
        for bar,value in zip(bars,y):ax.text(bar.get_x()+bar.get_width()/2,value+.07,f"{value:.3f}",ha="center",va="bottom",fontsize=6.6,rotation=90)
    ax.set_xticks(x,["Batch 1","Batch 4*"]);ax.set_ylabel("16-step decode forward estimate (ms)")
    ax.set_ylim(0,max(r["decode_ms"] for r in rows)*1.24)
    ax.set_title("a  Conditional A/B resource-model pilot",loc="left",fontweight="bold")
    ax.legend(ncol=2,fontsize=7,loc="upper left")
    ax=axes[1];ax.axis("off")
    cells=[[f"B{batch}"+("*" if batch==4 else ""),"384","0","0"] for batch in (1,4)]
    table=ax.table(cellText=cells,colLabels=["Setting","GPU","PIM","EMA"],cellLoc="center",
        colWidths=[.33,.25,.2,.22],bbox=[0,.52,1,.27])
    table.auto_set_font_size(False);table.set_fontsize(8)
    for cell in table.get_celld().values():cell.set_linewidth(.4);cell.set_edgecolor("#C5C7CA")
    ax.set_title("b  B activation check (A+B arm)",loc="left",fontweight="bold")
    ax.text(0,.40,"All attention stays on GPU.\nNo completed PIM samples;\nfeedback efficacy is untested.",va="top",fontsize=8,linespacing=1.5)
    ax.text(0,.12,"C disabled in every arm.\nMissing C is not a zero-effect result.",va="top",fontsize=8,color="#8C493E",linespacing=1.5)
    fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.88,wspace=.34)
    fig.text(.09,.085,"GPT-2, S128/O16, seed 7, KV1024. One deterministic run per setting; no error bars.",fontsize=7)
    fig.text(.09,.045,"*B4 failed the independent dense absolute-error gate. Cached baseline and cross-arm outputs match.",fontsize=6.6,color="#8C493E")
    fig.text(.09,.008,"Forward resource estimates exclude sampling argmax; formal end-to-end timing remains incomplete.",fontsize=6.6)
    exports=[]
    for ext in ("png","pdf","svg"):
        path=out/("conditional-ab-effects."+ext)
        fig.savefig(path,dpi=600,facecolor="white")
        exports.append(str(path))
    plt.close(fig)
    selected={r["arm"]:r for r in diag}
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5))
    order=["fixed_A","fixed_software"]
    other=[selected[k]["decode_ms"]-selected[k]["atu_ms"]-selected[k]["dla_ms"] for k in order]
    prep=[selected[k]["atu_ms"]+selected[k]["dla_ms"] for k in order]
    axes[0].bar([0,1],other,color="#B6BDC4",label="All other necessary work")
    axes[0].bar([0,1],prep,bottom=other,color=["#587D9C","#BC886B"],label="Ingress / KV preparation")
    axes[0].set_xticks([0,1],["ATU ingress","Software DLA"]);axes[0].set_ylabel("16-step decode forward estimate (ms)")
    axes[0].set_title("a  A activation diagnostic: fixed AS+AV",loc="left",fontweight="bold")
    axes[0].set_ylim(0,max(selected[k]["decode_ms"] for k in order)*1.35)
    for i,k in enumerate(order):axes[0].text(i,selected[k]["decode_ms"]+.12,f'{selected[k]["decode_ms"]:.3f}',ha="center",fontsize=8)
    axes[0].legend(loc="upper left",fontsize=6.8)
    cats=[("GPU compute","gpu_compute_ms"),("Fused output","fused_output_ms"),("KV merge","fused_merge_ms"),("PIM service*","pim_compute_ms")]
    first=[selected["fixed_A"][field] for _,field in cats]
    second=[selected["fixed_software"][field] for _,field in cats]
    y=np.arange(len(cats))
    axes[1].barh(y-.16,first,.3,color="#587D9C",label="ATU ingress")
    axes[1].barh(y+.16,second,.3,color="#BC886B",label="Software DLA")
    axes[1].set_yticks(y,[label for label,_ in cats]);axes[1].invert_yaxis()
    axes[1].set_xlabel("Retained work (ms)")
    axes[1].set_title("b  Computation is retained",loc="left",fontweight="bold")
    axes[1].legend(fontsize=7,loc="lower right")
    fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.86,wspace=.48)
    fig.text(.09,.075,"*PIM kernel stage includes mode/input upload. Transfer and sync are also retained.",fontsize=6.8)
    fig.text(.09,.025,"Resource estimates; no new live PIM timing. ATU: 16 FP16 lanes/cycle, declared before runs.",fontsize=6.8)
    for ext in ("png","pdf","svg"):
        path=out/("fixed-pim-a-diagnostic."+ext)
        fig.savefig(path,dpi=600,facecolor="white");exports.append(str(path))
    plt.close(fig)
    report=dict(status="exploratory_AB_complete_C_pending_B4_dense_gate_FAILED",primary_rows=rows,conditional_effects=effects,
        diagnostic_rows=diag,cross_arm_checks=checks,diagnostic_bitwise=eq,
        historical_real_PIM_prefix_bitwise=prefix,independent_reference=str(study/"independent-reference/validation.json"),
        independent_reference_status=independent["status"],
        dense_gate_by_batch=dense_by_batch,cached_baseline_status=cached["status"],
        supplementary_collector_status=supplementary["status"],
        formal_end_to_end_timing_complete=False,
        timing_exclusions=["sampling argmax", "host/runtime/launch overhead not represented in architectural model"],
        formal_four_arm_completed=False,C="pending user target or explicit fixture permission",
        source_data=["summary.csv","conditional-effects.csv","fixed-pim-diagnostic.csv","atu-work.csv","scheduler-activation.csv"],
        exports={path:sha(path) for path in exports},seed=7,
        uncertainty="model assumptions, not statistical confidence intervals",
        plan_sha256=sha(study/"plan.json"),analysis_source_sha256=sha(__file__))
    dump(out/"summary.json",report)
    print(json.dumps(dict(status=report["status"],effects=effects,diagnostic=diag),indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
