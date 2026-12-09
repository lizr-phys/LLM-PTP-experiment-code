#!/usr/bin/env python3
"""Export only completed evidence, with exploratory figures and scope labels."""
import argparse,csv,datetime,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import read_json,dump_json,write_csv,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir",required=True);p.add_argument("--output-dir")
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    study=(ROOT/a.study_dir).resolve()
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    out=(ROOT/a.output_dir).resolve() if a.output_dir else study/"analysis"/stamp
    if not study.is_relative_to(ROOT) or not out.is_relative_to(ROOT):p.error("Stay inside PAISE")
    out.mkdir(parents=True,exist_ok=False)
    state=read_json(study/"study.json");plan=read_json(study/"plan.json")
    m1=[];m2=[];m3=[];m3_summaries=[]
    for ident,case in state["cases"].items():
        for stage,target in (("m1",m1),("m2",m2)):
            if not case.get(stage):continue
            summary=read_json(Path(case[stage])/"summary.json")
            if stage=="m1":
                target.extend(dict(case=ident,**row) for row in summary["cases"])
            else:target.append(dict(case=ident,**summary))
        if case.get("m3"):
            folder=Path(case["m3"]);m3_summaries.append(dict(case=ident,**read_json(folder/"summary.json")))
            with (folder/"growth.csv").open() as stream:
                m3.extend(dict(case=ident,**row) for row in csv.DictReader(stream))
    write_csv(out/"m1.csv",m1);write_csv(out/"m2.csv",m2);write_csv(out/"m3.csv",m3)
    required={case["id"] for case in plan["config"]["m1"]["cases"]}
    expected_m3={plan["config"]["m3"]["gpt2_case"],plan["config"]["m3"]["llama_case"]}
    complete=dict(m1=required.issubset({r["case"] for r in m1}),
                  m2=required.issubset({r["case"] for r in m2}),
                  m3_planned_scope=expected_m3.issubset({r["case"] for r in m3_summaries}))
    result=dict(status="complete_planned_scope" if all(complete.values()) else "partial",
        completion=complete,m1=m1,m2=m2,m3=m3_summaries,
        m3_outputs_are_full_layer_trace_replay_not_new_generation=True,
        existing_m1_historical_results_replaced=False,
        source_study_sha256=sha(study/"study.json"),plan_sha256=sha(study/"plan.json"),
        budget_record=state["limits"],ledger=state["ledger"],
        scope="M1 actual decoding; M2 attention-only offline placement audit; M3 matched-prefix and continuous decode trace replay",
        source_runs=state["cases"])
    dump_json(out/"summary.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "savefig.dpi":180,"pdf.fonttype":42})
    if m1:
        fig,ax=plt.subplots(figsize=(max(7,len(m1)*1.5),4.5),layout="constrained")
        x=np.arange(len(m1));bottom=np.zeros(len(m1))
        for key,label,color in (
            ("standalone_layout_ms","Standalone layout","#4477AA"),
            ("fused_output_ms","Fused output reduction/layout","#EE6677"),
            ("fused_masked_update_ms","Fused masked update","#CCBB44")):
            values=np.array([row[key]/row["decode_ms"]*100 for row in m1])
            ax.bar(x,values,bottom=bottom,label=label,color=color);bottom+=values
        ax.set_xticks(x,[row["case"] for row in m1],rotation=20,ha="right")
        ax.set_ylabel("Fraction of full decode latency (%)")
        ax.set_title("M1: measured GPU adaptation, fused work reported separately")
        ax.legend(fontsize=8)
        fig.savefig(out/"m1-overhead.png");fig.savefig(out/"m1-overhead.pdf");plt.close(fig)
    if m2:
        fig,ax=plt.subplots(figsize=(7,4.5),layout="constrained")
        bars=ax.bar([row["case"] for row in m2],[row["material_wrong_rate"]*100 for row in m2],color="#4477AA")
        ax.bar_label(bars,labels=[f'{row["material_wrong_rate"]*100:.2f}%\n(n={row["eligible_execution_count"]})'
                                  for row in m2],padding=5,fontsize=9)
        ax.set_ylabel("Materially wrong placement executions (%)")
        ax.set_ylim(0,max(5,max(row["material_wrong_rate"]*100 for row in m2)*1.2))
        ax.tick_params(axis="x",rotation=20)
        ax.set_title("M2: frozen AS/AV static plan; >5% cost disadvantage")
        fig.savefig(out/"m2-misplacement.png");fig.savefig(out/"m2-misplacement.pdf");plt.close(fig)
    for ident in sorted({row["case"] for row in m3}):
        selected=[row for row in m3 if row["case"]==ident]
        x=np.arange(len(selected));contexts=[str(int(row["context_length"])) for row in selected]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for field,label,style in (("static_k_imbalance","K static","-o"),("balanced_k_imbalance","K reference","--o"),
                                  ("static_v_imbalance","V static","-s"),("balanced_v_imbalance","V reference","--s")):
            axes[0].plot(x,[float(row[field]) for row in selected],style,label=label)
        axes[0].set_ylabel("Max / mean valid KV bytes per bank")
        axes[0].legend(fontsize=8)
        axes[1].plot(x,[float(row["slowdown"])*100 for row in selected],"-o",label="PIM service")
        if "trace_token_slowdown" in selected[0] and selected[0]["trace_token_slowdown"]:
            axes[1].plot(x,[float(row["trace_token_slowdown"])*100 for row in selected],"-s",label="Full-layer trace")
        axes[1].axhline(5,color="gray",linestyle=":",label="5% diagnostic threshold")
        axes[1].axhline(0,color="black",linewidth=.6)
        axes[1].set_ylabel("Static vs matched reference latency change (%)")
        axes[1].legend(fontsize=8)
        continuous=[j for j,row in enumerate(selected) if str(row.get("continuous_decode_member","")).lower()=="true"]
        for ax in axes:
            ax.set_xticks(x,contexts,rotation=40,ha="right")
            ax.set_xlabel("Sampled KV context (unequal intervals)")
            if continuous:ax.axvspan(min(continuous)-.35,max(continuous)+.35,color="#BBBBBB",alpha=.18,zorder=0)
        fig.suptitle("M3 "+ident+": matched layouts; shaded region = continuous decode")
        fig.savefig(out/(ident+"-growth.png"));fig.savefig(out/(ident+"-growth.pdf"));plt.close(fig)
    dump_json(study/"latest-analysis.json",dict(directory=str(out),status=result["status"],
        summary_sha256=sha(out/"summary.json")))
    print("MOTIVATION_ANALYSIS",out,result["status"])
if __name__=="__main__":main()
