#!/usr/bin/env python3
"""Export audited M1-only batch results as Chinese CSV, Markdown and Python figures."""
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
    labels={"gpu_only":"GPU-only","paise":"固定AS+AV"};paise=[r for r in rows if r["mode"]=="paise"]
    write_csv(out/"M1-批量结果.csv",[{"batch":r["batch"],"模式":labels[r["mode"]],
        "整批4步decode_ms":r["decode_ms"],"每步延迟_ms":r["mean_step_ms"],
        "摊销每输出token_ms":r["amortized_output_token_ms"],"吞吐_token每秒":r["throughput_tokens_s"],
        "广义适配_ms":r["broad_gpu_adaptation_ms"],"广义适配占decode_百分比":r["broad_gpu_adaptation_fraction"]*100,
        "独立布局准备_ms":r["standalone_layout_ms"],"独立布局准备占decode_百分比":r["standalone_layout_fraction"]*100,
        "prefill_ms_主指标外":r["prefill_ms"],"初始化_ms_主指标外":r["initialization_ms"],
        "宿主峰值RSS_MiB":r["peak_host_rss_mib"],"复用V1":r["reused"]} for r in rows])
    write_csv(out/"M1-适配分项.csv",[{"batch":r["batch"],"输入布局_ms":r["input_layout_ms"],
        "KV索引_ms":r["kv_index_layout_ms"],"蓝色_独立布局准备_ms":r["standalone_layout_ms"],
        "红色_融合输出归约_ms":r["fused_output_ms"],"黄色_融合掩码合并_ms":r["fused_masked_update_ms"],
        "广义适配合计_ms":r["broad_gpu_adaptation_ms"],"蓝色占decode_百分比":r["standalone_layout_fraction"]*100,
        "红色占decode_百分比":100*r["fused_output_ms"]/r["decode_ms"],
        "黄色占decode_百分比":100*r["fused_masked_update_ms"]/r["decode_ms"],
        "广义适配占decode_百分比":r["broad_gpu_adaptation_fraction"]*100} for r in paise])
    write_csv(out/"M1-逐步.csv",[{"batch":r["batch"],"模式":labels[r["mode"]],"第几步":r["token"]+1,
        "KV有效长度":r["context_length"],"整批本步_ms":r["total_ms"],
        "本步摊销每token_ms":r["amortized_output_token_ms"],"本步吞吐_token每秒":r["throughput_tokens_s"],
        "输入布局_ms":r["input_layout_ms"],"KV索引_ms":r["kv_index_layout_ms"],
        "融合输出归约_ms":r["fused_output_reduction_layout_ms"],"融合掩码合并_ms":r["fused_masked_update_ms"]} for r in steps])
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
    font=next((f for f in ("Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei") if f in available),None)
    if font is None:raise RuntimeError("Existing CJK font needed for Chinese charts; none installed by this script")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":[font,"DejaVu Sans"],"font.size":9,
        "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"svg.fonttype":"none","pdf.fonttype":42})
    def save(fig,name):
        for suffix in ("png","pdf","svg"):fig.savefig(out/(name+"."+suffix),dpi=300,bbox_inches="tight")
        plt.close(fig)
    batches=[1,*cfg["batches"]];x=np.arange(len(batches));colors={"gpu_only":"#777777","paise":"#3776AB"}
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.25),layout="constrained")
    for ax,key,title,unit in zip(axes,("decode_ms","amortized_output_token_ms","throughput_tokens_s"),
        ("整批4步解码时间","摊销每输出token时间","整批输出吞吐"),("ms","ms / token","token / s")):
        for i,mode in enumerate(cfg["modes"]):
            rs=[r for r in rows if r["mode"]==mode]
            bars=ax.bar(x+(i-.5)*.35,[r[key] for r in rs],width=.35,color=colors[mode],label=labels[mode])
            ax.bar_label(bars,fmt="%.3f" if key!="throughput_tokens_s" else "%.0f",fontsize=7,padding=2)
        ax.set_xticks(x,[str(b) for b in batches]);ax.set_xlabel("batch");ax.set_ylabel(unit)
        ax.set_title(title,fontsize=10);ax.margins(y=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle("GPT-2：仅增加batch（S128 / O4 / 512 GB/s / KV1024 / seed7）",fontsize=11)
    save(fig,"m1-batch-performance")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.6))
    for ax,percent in zip(axes,(False,True)):
        bottom=np.zeros(len(batches))
        for key,label,color in (("standalone_layout_ms","独立布局准备（输入＋索引）","#4477AA"),
            ("fused_output_ms","融合输出归约与整理","#EE6677"),("fused_masked_update_ms","融合掩码合并","#CCBB44")):
            vals=np.array([r[key]/r["decode_ms"]*100 if percent else r[key] for r in paise])
            ax.bar(x,vals,bottom=bottom,label=label,color=color,width=.6);bottom+=vals
        for j,val in enumerate(bottom):ax.text(x[j],val+max(bottom)*.025,f"{val:.2f}%" if percent else f"{val:.4f}",ha="center",fontsize=8)
        ax.set_xticks(x,[str(b) for b in batches]);ax.set_xlabel("batch")
        ax.set_ylabel("占整批decode（%）" if percent else "4步合计（ms）");ax.set_ylim(0,max(bottom)*1.18)
        ax.set_title("适配相关kernel占比" if percent else "适配相关kernel绝对时间",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,fontsize=8,bbox_to_anchor=(.5,.07))
    fig.text(.5,.015,"蓝色仅为独立布局准备；红黄含融合算术，三色不能全部当作可消除的纯重排。",ha="center",fontsize=8)
    fig.subplots_adjust(bottom=.30,top=.86,wspace=.30);save(fig,"m1-batch-adaptation")
    report=dict(status="complete",scope=cfg["scope"],config=cfg,geometry=plan["geometry"],rows=rows,numerical=proofs,
        ledger=state["ledger"],consumed_wall_seconds=state["consumed_wall_seconds"],figure_contract=contract,font=font,
        normalization=dict(batch_decode="T for O=4",step="T/O; one synchronous batch step",
            amortized_token="T/(B*O), not single-request latency",throughput="B*O/(T seconds)"),
        source_plan_sha256=sha(study/"plan.json"),source_state_sha256=sha(study/"study.json"),paper_performance_reproduced=False)
    dump(out/"summary.json",report)
    md=["# M1 batch对照：已完成","","GPT-2完整12层，S128/O4、512 GB/s、seed7、KV预留1024。B1复用V1并重新核验。",
        "主指标排除prefill与初始化。每步=T/4；摊销每token=T/(4B)，不等同单请求延迟；吞吐=4B/T。","",
        "| batch | 模式 | 整批/ms | 每步/ms | 摊销每token/ms | token/s | 广义适配占比 |",
        "|---:|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['batch']} | {labels[r['mode']]} | {r['decode_ms']:.6f} | {r['mean_step_ms']:.6f} | {r['amortized_output_token_ms']:.6f} | {r['throughput_tokens_s']:.2f} | {100*r['broad_gpu_adaptation_fraction']:.4f}% |" for r in rows]
    md += ["","蓝色只含独立输入与KV索引准备；输出归约和掩码合并含有用算术。两模式总时间差不是DLA。",
        "无Ideal、M2或M3新运行。单次确定性模型结果，无实体MI100校准或统计置信区间。",
        "summary.json含来源目录、SHA256、数值和时钟证明。M1-*.csv是中文表；steps.csv逐步；operators.csv算子合计。"]
    (out/"README.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print("M1_BATCH_ANALYSIS",out)
if __name__=="__main__":main()
