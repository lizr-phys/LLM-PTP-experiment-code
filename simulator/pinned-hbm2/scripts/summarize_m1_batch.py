#!/usr/bin/env python3
"""Export audited M1-only batch results as CSV, Markdown and Python figures."""
import argparse,collections,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from paise.motivation import read_json as read,dump_json as dump,write_csv,sha,m1_measure,events,semantic_kind
from run_m1_batch import audit,inside

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--study-dir",required=True)
    p.add_argument("--output-dir");a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    study=inside(a.study_dir);state=read(study/"study.json");plan=read(study/"plan.json");cfg=plan["config"]
    if state["status"]!="complete":raise ValueError("Incomplete campaign; missing groups are not filled")
    out=inside(a.output_dir) if a.output_dir else study/"analysis";out.mkdir(parents=True,exist_ok=False)
    rows=[];steps=[];ops=[];proofs={}
    for batch in [1,*cfg["batches"]]:
        case=state["cases"][str(batch)];proofs[str(batch)]=audit(case,cfg,batch)
        for mode in cfg["modes"]:
            run=Path(case[mode]);r=read(run/"result.json");es=events(run);hz=r["timing"]["tick_hz"]
            row,tokens,_=m1_measure(run)
            row.update(reused=case["reused"],mean_step_ms=row["decode_ms"]/cfg["output_length"],
                amortized_output_token_ms=row["decode_ms"]/(batch*cfg["output_length"]),
                throughput_tokens_s=batch*cfg["output_length"]/r["timing"]["simulated_seconds"],
                prefill_ms=sum(e["duration_ticks"] for e in es if e["phase"]=="prefill")/hz*1000,
                initialization_ms=sum(e["duration_ticks"] for e in es if e["phase"]=="initialization")/hz*1000,
                peak_host_rss_mib=r["peak_host_rss_kib"]/1024)
            for c in ("gpu_compute","kv_update","pim_compute","transfer","sync","dla"):
                row[c+"_ms"]=sum(e["duration_ticks"] for e in es if e["phase"]=="decode" and e["category"]==c)/hz*1000
            for kind in ("input_layout","kv_index_layout","fused_output_reduction_layout","fused_masked_update"):
                row[kind+"_ms"]=sum(e["duration_ticks"] for e in es if e["phase"]=="decode" and semantic_kind(e)==kind)/hz*1000
            if abs(sum(row[c+"_ms"] for c in ("gpu_compute","kv_update","pim_compute","transfer","sync","dla"))-row["decode_ms"])>1e-10:
                raise ValueError("Exclusive component accounting differs")
            rows.append(row)
            steps.extend(dict(batch=batch,mode=mode,**t,amortized_output_token_ms=t["total_ms"]/batch,
                throughput_tokens_s=1000*batch/t["total_ms"]) for t in tokens)
            sums=collections.defaultdict(int)
            for e in es:
                if e["phase"]=="decode":sums[(e["name"],e["category"])]+=e["duration_ticks"]
            ops.extend(dict(batch=batch,mode=mode,name=n,category=c,decode_ms=t/hz*1000,
                source_run=str(run)) for (n,c),t in sums.items())
    write_csv(out/"summary.csv",rows);write_csv(out/"steps.csv",steps);write_csv(out/"operators.csv",ops)
    labels={"gpu_only":"GPU-only","paise":"Fixed AS+AV"};paise=[r for r in rows if r["mode"]=="paise"]
    write_csv(out/"M1-batch-results.csv",[{"batch":r["batch"],"mode":labels[r["mode"]],
        "batch_decode_4_steps_ms":r["decode_ms"],"latency_per_step_ms":r["mean_step_ms"],
        "amortized_ms_per_output_token":r["amortized_output_token_ms"],"throughput_tokens_per_s":r["throughput_tokens_s"],
        "total_layout_adaptation_ms":r["broad_gpu_adaptation_ms"],"total_layout_adaptation_percent":r["broad_gpu_adaptation_fraction"]*100,
        "layout_preparation_ms":r["standalone_layout_ms"],"layout_preparation_percent":r["standalone_layout_fraction"]*100,
        "prefill_ms_excluded":r["prefill_ms"],"initialization_ms_excluded":r["initialization_ms"],
        "peak_host_rss_MiB":r["peak_host_rss_mib"],"reused_v1":r["reused"]} for r in rows])
    write_csv(out/"M1-layout-breakdown.csv",[{"batch":r["batch"],"input_layout_ms":r["input_layout_ms"],
        "kv_index_ms":r["kv_index_layout_ms"],"layout_preparation_ms":r["standalone_layout_ms"],
        "fused_reduction_layout_ms":r["fused_output_ms"],"fused_masked_merge_ms":r["fused_masked_update_ms"],
        "total_layout_adaptation_ms":r["broad_gpu_adaptation_ms"],"layout_preparation_percent":r["standalone_layout_fraction"]*100,
        "fused_reduction_layout_percent":100*r["fused_output_ms"]/r["decode_ms"],
        "fused_masked_merge_percent":100*r["fused_masked_update_ms"]/r["decode_ms"],
        "total_layout_adaptation_percent":r["broad_gpu_adaptation_fraction"]*100} for r in paise])
    write_csv(out/"M1-step-breakdown.csv",[{"batch":r["batch"],"mode":labels[r["mode"]],"step":r["token"]+1,
        "valid_kv_length":r["context_length"],"batch_step_ms":r["total_ms"],
        "step_ms_per_token":r["amortized_output_token_ms"],"step_throughput_tokens_per_s":r["throughput_tokens_s"],
        "input_layout_ms":r["input_layout_ms"],"kv_index_ms":r["kv_index_layout_ms"],
        "fused_reduction_ms":r["fused_output_reduction_layout_ms"],"fused_masked_merge_ms":r["fused_masked_update_ms"]} for r in steps])
    contract=dict(conclusion="Compare batch scaling under the unchanged V1 conditions, retaining absolute adaptation and its decode fraction.",
        evidence=["complete batch decode","amortized token cost and aggregate throughput","separate adaptation categories"],
        archetype="quantitative grid",backend="Python/matplotlib",formats=["png","pdf","svg"],
        sampling="One deterministic simulation per mode/batch; B1 reused and reaudited; no statistical error bars",
        risks=["amortized cost is not request latency","blue is not all DLA","red/yellow contain useful arithmetic",
               "two-mode difference is not DLA","no measured MI100 calibration","prefill/initialization excluded"])
    dump(out/"figure-contract.json",contract)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ("DejaVu Sans", "Liberation Sans", "Arial") if f in available),None)
    if font is None:raise RuntimeError("A sans-serif font is required")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":[font,"DejaVu Sans"],"font.size":9,
        "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"svg.fonttype":"none","pdf.fonttype":42})
    def save(fig,name):
        for suffix in ("png","pdf","svg"):fig.savefig(out/(name+"."+suffix),dpi=300,bbox_inches="tight")
        plt.close(fig)
    batches=[1,*cfg["batches"]];x=np.arange(len(batches));colors={"gpu_only":"#777777","paise":"#3776AB"}
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.25),layout="constrained")
    for ax,key,title,unit in zip(axes,("decode_ms","amortized_output_token_ms","throughput_tokens_s"),
        ("Batch decoding time (4 steps)","Amortized time per token","Batch throughput"),("ms","ms / token","token / s")):
        for i,mode in enumerate(cfg["modes"]):
            rs=[r for r in rows if r["mode"]==mode]
            bars=ax.bar(x+(i-.5)*.35,[r[key] for r in rs],width=.35,color=colors[mode],label=labels[mode])
            ax.bar_label(bars,fmt="%.3f" if key!="throughput_tokens_s" else "%.0f",fontsize=7,padding=2)
        ax.set_xticks(x,[str(b) for b in batches]);ax.set_xlabel("batch");ax.set_ylabel(unit)
        ax.set_title(title,fontsize=10);ax.margins(y=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle("GPT-2 batch sweep (S128 / O4 / 512 GB/s / KV1024 / seed 7)",fontsize=11)
    save(fig,"m1-batch-performance")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.6))
    for ax,percent in zip(axes,(False,True)):
        bottom=np.zeros(len(batches))
        for key,label,color in (("standalone_layout_ms","Layout preparation (input + index)","#4477AA"),
            ("fused_output_ms","Fused reduction and layout","#EE6677"),("fused_masked_update_ms","Fused masked merge","#CCBB44")):
            vals=np.array([r[key]/r["decode_ms"]*100 if percent else r[key] for r in paise])
            ax.bar(x,vals,bottom=bottom,label=label,color=color,width=.6);bottom+=vals
        for j,val in enumerate(bottom):ax.text(x[j],val+max(bottom)*.025,f"{val:.2f}%" if percent else f"{val:.4f}",ha="center",fontsize=8)
        ax.set_xticks(x,[str(b) for b in batches]);ax.set_xlabel("batch")
        ax.set_ylabel("Batch decode time (%)" if percent else "Four steps (ms)");ax.set_ylim(0,max(bottom)*1.18)
        ax.set_title("Adaptation kernel share" if percent else "Adaptation kernel time",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,fontsize=8,bbox_to_anchor=(.5,.07))
    fig.text(.5,.015,"Blue denotes layout preparation. Red and yellow also include arithmetic that must be retained.",ha="center",fontsize=8)
    fig.subplots_adjust(bottom=.30,top=.86,wspace=.30);save(fig,"m1-batch-adaptation")
    report=dict(status="complete",scope=cfg["scope"],config=cfg,geometry=plan["geometry"],rows=rows,numerical=proofs,
        ledger=state["ledger"],consumed_wall_seconds=state["consumed_wall_seconds"],figure_contract=contract,font=font,
        normalization=dict(batch_decode="T for O=4",step="T/O; one synchronous batch step",
            amortized_token="T/(B*O), not single-request latency",throughput="B*O/(T seconds)"),
        source_plan_sha256=sha(study/"plan.json"),source_state_sha256=sha(study/"study.json"),paper_performance_reproduced=False)
    dump(out/"summary.json",report)
    md=["# M1 batch comparison","","GPT-2, 12 layers, S128/O4, 512 GB/s, seed 7, KV capacity 1024. Batch 1 reuses the verified V1 run.",
        "The primary time T excludes prefill and initialization. Step time is T/4, amortized time per token is T/(4B), and throughput is 4B/T. Amortized time differs from individual request latency.","",
        "| Batch | Mode | Batch ms | Step ms | Amortized ms/token | Tokens/s | Adaptation share |",
        "|---:|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['batch']} | {labels[r['mode']]} | {r['decode_ms']:.6f} | {r['mean_step_ms']:.6f} | {r['amortized_output_token_ms']:.6f} | {r['throughput_tokens_s']:.2f} | {100*r['broad_gpu_adaptation_fraction']:.4f}% |" for r in rows]
    md += ["","Blue covers preparation and KV indexing. Output reduction and masked merge also perform arithmetic. The time difference between modes includes costs beyond DLA.",
        "This deterministic run uses a resource model without physical MI100 calibration or sampling intervals. It excludes new Ideal, M2 and M3 runs.",
        "summary.json records sources, hashes, numerical checks and clocks. M1-*.csv contains summaries, steps.csv gives individual steps and operators.csv groups costs by operator."]
    (out/"README.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print("M1_BATCH_ANALYSIS",out)
if __name__=="__main__":main()
