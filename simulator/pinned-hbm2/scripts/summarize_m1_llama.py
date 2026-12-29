#!/usr/bin/env python3
"""Export only completed, qualified Llama M1 cases; preserve the old GPT-2 figures."""
import argparse, datetime, json, math, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from paise.motivation import read_json as read,dump_json as dump,write_csv,sha,m1_measure
from run_m1_batch import inside
from plot_m1_publication import configure,legend,PARTS,values,save
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

def need(ok,message):
    if not ok: raise ValueError(message)

def plots(rows,conditions,batches,out):
    configure()
    grid={(r["condition"],r["batch"]):r for r in rows if r["mode"]=="paise"}
    maximum=max(sum(values(r)) for r in grid.values())
    step=10**math.floor(math.log10(maximum))
    if maximum/step<2: step/=5
    elif maximum/step<5: step/=2
    ceiling=step*math.ceil(maximum*1.22/step)
    ticks=np.arange(0,ceiling+step*.1,step)
    if len(ticks)>6: ticks=ticks[::2]
    footer=("\u2020 GPU/PIM token divergence; independent FP16 replay matches."
            if any(not r["gpu_tokens_equal"] for r in grid.values()) else
            "Full 32-layer shape; deterministic untrained weights; simulation.")
    count=len(conditions);width_mm=183 if count>1 else 120
    fig=plt.figure(figsize=(width_mm/25.4,112/25.4),facecolor="white")
    ax=fig.add_axes((-.035,.14,1.01,.79),projection="3d",proj_type="ortho")
    xs=[];ys=[];zs=[];hs=[];faces=[]
    width=.56;depth=.58
    for i,condition in enumerate(conditions):
        for j,batch in enumerate(batches):
            row=grid.get((condition["id"],batch))
            if row is None:
                ax.text(i*1.5,j*1.1,ceiling*.025,"n.r.",ha="center",fontsize=7,color="#666666")
                continue
            bottom=0
            for height,(_,_,colour) in zip(values(row),PARTS):
                xs.append(i*1.5-width/2);ys.append(j*1.1-depth/2);zs.append(bottom);hs.append(height)
                rgb=np.array(colors.to_rgb(colour))
                faces.extend([tuple(rgb*.86),tuple(rgb+(1-rgb)*.18),tuple(rgb),
                    tuple(rgb*.94),tuple(rgb*.96),tuple(rgb*.86)])
                bottom+=height
            ax.text(i*1.5,j*1.1,bottom+ceiling*.026,
                f"{bottom:.2f}"+("" if row["gpu_tokens_equal"] else "\u2020"),
                ha="center",va="bottom",fontsize=8,color="#202020")
    bars=ax.bar3d(xs,ys,zs,width,depth,hs,color=faces,shade=False,
        edgecolor="#3B3B3B",linewidth=.30,zsort="average")
    bars.set_clip_on(False)
    ax.set(xlim=(-.55,(count-1)*1.5+.55),ylim=(-.55,(len(batches)-1)*1.1+.55),zlim=(0,ceiling))
    ax.set_xticks([i*1.5 for i in range(count)],
        [f"Context S = {c['input_length']}\nGPU {c['bandwidth_GBs']} GB/s" for c in conditions])
    ax.set_yticks([j*1.1 for j in range(len(batches))],[str(b) for b in batches])
    ax.set_zticks(ticks)
    ax.tick_params(axis="x",pad=0,labelsize=8.2)
    ax.tick_params(axis="y",pad=-1,labelsize=8.2)
    ax.tick_params(axis="z",pad=0,labelsize=8)
    ax.set_xlabel("")
    ax.set_ylabel("Batch size",labelpad=5,fontsize=9)
    ax.set_box_aspect((max(1.8,1.3*count),3.15,2.25),zoom=1.27);ax.view_init(elev=24,azim=-58)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_visible(False);axis.line.set_color("#333333");axis.line.set_linewidth(.65)
        axis._axinfo["tick"]["linewidth"]={True:.6,False:.5}
    ax.xaxis._axinfo["grid"]["linewidth"]=0;ax.yaxis._axinfo["grid"]["linewidth"]=0
    ax.zaxis._axinfo["grid"].update(color="#DEDEDE",linewidth=.45,linestyle="-")
    fig.text(.055,.907,"Llama2-7B shape",weight="bold",fontsize=9)
    fig.text(.97,.55,"Share of PAISE decode (%)",rotation=90,va="center",ha="center",fontsize=9)
    legend(fig);fig.text(.5,.024,footer,ha="center",fontsize=7,color="#444444")
    qa={"3d_text_overflow":save(fig,out,"llama-m1-cuboids-en",False)}
    fig,axes=plt.subplots(1,count,figsize=((183 if count>1 else 120)/25.4,72/25.4),sharey=True,squeeze=False)
    axes=axes.ravel()
    fig.subplots_adjust(left=.13 if count==1 else .078,right=.99,bottom=.245,top=.77,wspace=.18)
    for i,(ax,c) in enumerate(zip(axes,conditions)):
        bottom=np.zeros(len(batches));rs=[grid.get((c["id"],b)) for b in batches]
        for k,(_,_,colour) in enumerate(PARTS):
            heights=np.array([values(r)[k] if r else 0 for r in rs])
            ax.bar(np.arange(len(batches)),heights,bottom=bottom,width=.62,color=colour,
                edgecolor="#FFFFFF",linewidth=.45,zorder=3);bottom+=heights
        for j,(total,row) in enumerate(zip(bottom,rs)):
            label=(f"{total:.2f}"+("" if row["gpu_tokens_equal"] else "\u2020")) if row else "n.r."
            ax.text(j,total+ceiling*.02,label,ha="center",fontsize=8)
        ax.set(xlim=(-.55,len(batches)-.45),ylim=(0,ceiling),
            xticks=range(len(batches)),xticklabels=[str(b) for b in batches],yticks=ticks)
        ax.set_title(f"S = {c['input_length']}, {c['bandwidth_GBs']} GB/s",pad=7,fontsize=9)
        ax.text(-.02,1.1,chr(97+i),transform=ax.transAxes,fontweight="bold",fontsize=10)
        ax.spines[["top","right"]].set_visible(False);ax.tick_params(direction="out",length=2.7,pad=3)
        ax.set_axisbelow(True);ax.grid(axis="y",color="#E1E1E1",linewidth=.45,zorder=0)
    axes[0].set_ylabel("Share of PAISE decode (%)",labelpad=6)
    fig.supxlabel("Batch size",y=.112,fontsize=9);legend(fig)
    fig.text(.5,.023,footer,ha="center",fontsize=7,color="#444444")
    qa["2d_text_overflow"]=save(fig,out,"llama-m1-breakdown-en",False)
    return qa

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir",default="results/m1-llama-20261022-v2")
    p.add_argument("--output-dir")
    p.add_argument("--resource-limited",action="store_true",help="Finalize only the verified B4 memory-guard stop; retain the stopped campaign")
    a=p.parse_args();need(sys.platform=="linux","Execute on Ubuntu")
    study=inside(a.study_dir);state=read(study/"study.json");plan=read(study/"plan.json")
    cfg=plan["config"]
    resource=None
    decisions=dict(state["optional_batch_decisions"])
    figure_contract=inside(cfg["figure_contract"])
    if state["status"]!="complete":
        need(a.resource_limited and state["status"]=="stopped" and
             state.get("failure")=="Memory guard stopped A-b4-paise; preserve resource-stop.json and raw failure logs",
             "Study incomplete; no figure values will be invented")
        stop=study/"A-b4-paise-resource-stop.json";guard=read(stop)
        need(guard.get("resource_guard_triggered"),"Missing actual memory stop")
        need({k for k,v in state["cases"].items() if v.get("validated")}=={"A-b1","A-b2"} and
             set(state["cases"])=={"A-b1","A-b2","A-b4"},"Unexpected resource-limited scope")
        faileds=[q for q in inside(state["cases"]["A-b4"]["directory"]).glob("*-paise-*")
                 if (q/"execution.json").exists() and not read(q/"execution.json").get("completed")]
        need(len(faileds)==1,"Ambiguous failed run")
        failed=faileds[0];execution=read(failed/"execution.json")
        need(execution["exit_code"]==143 and not (failed/"result.json").exists(),"Failure evidence differs")
        logger=inside((failed/"runner.log").read_text().split("RUN_DIRECTORY=",1)[1].splitlines()[0])
        need("LLAMA_PROGRESS decode token 1 layer 0" in (logger/"stdout.log").read_text(),"Stop stage differs")
        gpu=inside(state["cases"]["A-b4"]["gpu_only"])
        gpu_row,_,_=m1_measure(gpu)
        need(read(gpu/"execution.json")["completed"] and gpu_row["batch"]==4,"B4 GPU run incomplete")
        resource=dict(status="finalized_with_resource_limit",campaign_status="stopped",failed_case="A-b4",
            actual_exit_code=143,completed=False,failed_run=str(failed),raw_logger=str(logger),
            guard=guard,paired_batches=[1,2],b4_gpu_only_run=str(gpu),b4_gpu_only_decode_ms=gpu_row["decode_ms"],
            reason="B4 hit the existing host-memory guard at the beginning of output step 2; no full PAISE result",
            B8="Not started after B4 memory guard; no B8 OOM or timing is claimed",
            memory_cause="Aggregate process-tree RSS and MemAvailable only; no exact allocator attribution",
            source_sha256={str(q):sha(q) for q in [stop,failed/"execution.json",failed/"config.json",
                failed/"versions.json",failed/"runner.log",logger/"metadata.json",logger/"stdout.log",gpu/"result.json"]})
        decisions["A"]=dict(batch=8,decision="skip_after_B4_memory_guard",reason=resource["B8"])
        figure_contract=ROOT/"configs/figures/m1_llama_resource_limited_20261023.json"
    for c in cfg["conditions"]:
        for b in cfg["batches"]:
            if resource and c["id"]=="A" and b==4: continue
            need(state["cases"].get(c["id"]+"-b"+str(b),{}).get("validated"),"Missing mandatory pair")
    rows=[];steps=[];proofs=[];legacy=[]
    for key,case in state["cases"].items():
        if not case.get("validated"):
            need(resource is not None and key=="A-b4","Unvalidated case: "+key)
            continue
        proof=read(inside(case["comparison"]))
        need(proof.get("usable_for_adaptation_plot") and proof["pim_reference"]["passed"],"Numerical qualification failed")
        need(sha(inside(case["reference"]))==proof["pim_reference"]["sha256"],"Reference changed")
        for path,digest in proof["artifacts_sha256"].items():need(sha(inside(path))==digest,"Raw artifact changed")
        condition=next(c for c in cfg["conditions"] if c["id"]==case["condition"])
        proofs.append(dict(id=key,comparison=case["comparison"],comparison_sha256=sha(inside(case["comparison"])),
            reference=case["reference"],reference_sha256=sha(inside(case["reference"])),
            passed=proof["passed"],gpu_tokens_equal=proof["gpu_tokens_equal"],qualification=proof["qualification"]))
        for mode in cfg["modes"]:
            run=inside(case[mode]);raw=read(run/"result.json");row,token_rows,events=m1_measure(run)
            need(len(token_rows)==4 and row["batch"]==case["batch"] and row["pim_kv_capacity"]==case["capacity"],
                "Run coordinates differ")
            need(math.isclose(row["decode_ms"],proof["seconds"][mode]*1000,abs_tol=1e-12),"Timing mismatch")
            need(math.isclose(sum(row[k] for k,_,_ in PARTS),row["broad_gpu_adaptation_ms"],abs_tol=1e-12),"DLA sum mismatch")
            row.update(id=key,condition=case["condition"],bandwidth_GBs=condition["bandwidth_GBs"],
                gpu_pim_bandwidth_GBs=raw["hardware"]["gpu"]["gpu_pim_bandwidth_GBs"],
                mean_step_ms=row["decode_ms"]/4,amortized_output_token_ms=row["decode_ms"]/(4*row["batch"]),
                throughput_tokens_s=4000*row["batch"]/row["decode_ms"],
                initialization_ms=sum(e["duration_ticks"] for e in events if e["phase"]=="initialization")/
                    raw["timing"]["tick_hz"]*1000,peak_host_rss_kib=raw["peak_host_rss_kib"],
                gpu_tokens_equal=proof["gpu_tokens_equal"],original_gpu_comparison_passed=proof["passed"],
                qualification=proof["qualification"],pim_reference_bitwise_matched=True,
                gpu_only_reused=mode=="gpu_only" and case.get("gpu_only_reused",False))
            if case["capacity"]==4096:legacy.append(row);continue
            rows.append(row)
            for t in token_rows:
                blue=t["input_layout_ms"]+t["kv_index_layout_ms"]
                red=t["fused_output_reduction_layout_ms"];gold=t["fused_masked_update_ms"]
                steps.append(dict(id=key,condition=case["condition"],input_length=row["input_length"],
                    bandwidth_GBs=row["bandwidth_GBs"],gpu_pim_bandwidth_GBs=row["gpu_pim_bandwidth_GBs"],
                    batch=row["batch"],mode=mode,step=t["token"],context_length=t["context_length"],
                    total_ms=t["total_ms"],amortized_output_token_ms=t["total_ms"]/row["batch"],
                    throughput_tokens_s=1000*row["batch"]/t["total_ms"],standalone_layout_ms=blue,
                    fused_output_ms=red,fused_masked_update_ms=gold,
                    standalone_layout_percent=100*blue/t["total_ms"],fused_output_percent=100*red/t["total_ms"],
                    fused_masked_update_percent=100*gold/t["total_ms"],
                    broad_gpu_adaptation_percent=100*t["broad_gpu_adaptation_fraction"],
                    gpu_tokens_equal=row["gpu_tokens_equal"],original_gpu_comparison_passed=proof["passed"],
                    pim_reference_bitwise_matched=True,source_run=str(run)))
    need((not legacy or len(legacy)==2) and len(rows)>=2*len(cfg["conditions"])*(2 if resource else len(cfg["batches"])),
         "Expected every configured mandatory parameter pair")
    out=inside(a.output_dir) if a.output_dir else study/"analysis"
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"summary.csv",rows);write_csv(out/"steps.csv",steps)
    if resource:
        dump(out/"resource-limit.json",resource)
        gpu_row.update(status="completed_GPU_only_without_PAISE_pair",qualification="Unpaired; PAISE memory stop")
        write_csv(out/"unpaired-b4-gpu-only.csv",[gpu_row])
    if legacy:write_csv(out/"original-kv4096-b1.csv",legacy)
    summary_rows=[]
    for r in rows+legacy:
        summary_rows.append({"condition":r["condition"],"initial_context_tokens":r["input_length"],"gpu_bandwidth_GBs":r["bandwidth_GBs"],
            "gpu_pim_bandwidth_GBs":r["gpu_pim_bandwidth_GBs"],"reserved_pim_kv_capacity":r["pim_kv_capacity"],
            "batch":r["batch"],"mode":"GPU-only" if r["mode"]=="gpu_only" else "Fixed AS+AV",
            "batch_decode_4_steps_ms":r["decode_ms"],"mean_step_ms":r["mean_step_ms"],
            "amortized_ms_per_output_token":r["amortized_output_token_ms"],"throughput_tokens_per_s":r["throughput_tokens_s"],
            "layout_preparation_ms":r["standalone_layout_ms"],"fused_reduction_layout_ms":r["fused_output_ms"],
            "fused_masked_merge_ms":r["fused_masked_update_ms"],
            "layout_preparation_percent":100*r["standalone_layout_ms"]/r["decode_ms"],
            "fused_reduction_layout_percent":100*r["fused_output_ms"]/r["decode_ms"],
            "fused_masked_merge_percent":100*r["fused_masked_update_ms"]/r["decode_ms"],
            "total_percent":100*r["broad_gpu_adaptation_fraction"],"initialization_ms":r["initialization_ms"],
            "peak_host_rss_KiB":r["peak_host_rss_kib"],"gpu_tokens_equal":r["gpu_tokens_equal"],
            "original_gpu_comparison_passed":r["original_gpu_comparison_passed"],"pim_reference_bitwise_matched":True,
            "numerical_notes":r["qualification"],"source_run":r["source_run"]})
    write_csv(out/"M1-Llama-results.csv",summary_rows)
    pair_rows=[]
    for c in cfg["conditions"]:
        for batch in sorted({r["batch"] for r in rows if r["condition"]==c["id"]}):
            pair={r["mode"]:r for r in rows if r["condition"]==c["id"] and r["batch"]==batch}
            g=pair["gpu_only"];r=pair["paise"]
            pair_rows.append("| "+str(batch)+" | "+f"{g['decode_ms']:.6f} | {r['decode_ms']:.6f} | {r['amortized_output_token_ms']:.6f} | {r['throughput_tokens_s']:.3f} | {100*r['broad_gpu_adaptation_fraction']:.4f}% | "+("yes" if r["gpu_tokens_equal"] else "no (trajectory divergence)")+" |")
    if resource:
        pair_rows.append("| 4 | "+f"{resource['b4_gpu_only_decode_ms']:.6f}"+" | Memory guard stopped the run | — | — | — | Incomplete pair |")
        pair_rows.append("| 8 | Not started | Not started | — | — | — | No run |")
    report_text="# Llama 2 M1 results\n\n"
    report_text+="All 32 layers with untrained quantile16 weights, S128, 512 GB/s GPU, O4, seed 7, KV capacity 1024 and fixed AS+AV.\n\n"
    report_text+="| Batch | GPU-only 4 steps (ms) | AS+AV 4 steps (ms) | AS+AV ms/token | AS+AV tokens/s | Combined share | GPU/PIM token match |\n"
    report_text+="|---:|---:|---:|---:|---:|---:|---|\n"+"\n".join(pair_rows)+"\n\n"
    report_text+="Blue covers layout preparation and red and yellow include arithmetic. The CSV reports times, shares, GPU-only metrics, initialization and peak RSS. See steps.csv for individual steps.\n\n"
    report_text+="The independent PIM FP16 replay must match bitwise. See summary.json/numerical and comparison.json for GPU comparisons and divergence. The PAISE–GPU gap includes costs beyond DLA.\n\n"
    report_text+="Resource decision for batch 8\n\n"
    for c,d in decisions.items():
        if "projected_b8_rss_kib" in d:
            report_text+="- "+c+" — "+d["decision"]+". Estimated peak at batch 8 was "+f"{d['projected_b8_rss_kib']/1048576:.3f}"+" GiB plus 1 GiB of headroom. Available memory at the time was "+f"{d['mem_available_kib']/1048576:.3f}"+" GiB.\n"
        else:
            report_text+="- A. The memory guard stopped batch 4. Batch 8 was never started, so it has no measured time, memory usage or out-of-memory result.\n"
    if resource:
        g=resource["guard"]
        report_text+="\nBatch 4 reached a peak process-tree footprint of "+f"{g['peak_process_tree_rss_kib']/1048576:.3f}"+" GiB and minimum MemAvailable of "+f"{g['min_mem_available_kib']/1048576:.3f}"+" GiB. Memory stayed below the 768 MiB threshold. The run exited with 143 and completed=false. study.json retains the stopped status. Only the two verified pairs at B1 and B2 appear in the figure. See resource-limit.json and unpaired-b4-gpu-only.csv.\n"
    (out/"M1-Llama-results.md").write_text(report_text)
    pairs={(r["condition"],r["batch"]) for r in rows}
    batches=sorted({b for _,b in pairs})
    qa=plots(rows,cfg["conditions"],batches,out)
    caption="""# Adaptation components across Llama2 context, bandwidth and batch size

Full 32-layer Llama2-7B shape with deterministic untrained quantile16 weights.
The x axis compares S=128 / GPU effective bandwidth 512 GB/s, S=512 / 512 GB/s,
and S=128 / 256 GB/s; the y axis is batch size with categorical spacing.
Each segment is its duration divided by the same case's complete four-step
PAISE batch decode time, times 100. The 2D readout uses identical values.

Blue is standalone input layout and KV-index preparation. Red is fused output
reduction and layout. Gold is fused masked KV merge. Red and gold contain
useful arithmetic. The stack is not all removable pure-layout overhead and
does not sum to 100%. PAISE minus GPU-only and historical Ideal are not exact
pure-layout counterfactuals. Decode excludes prefill and one-time initialization.

Output=4, seed=7, PIM KV reservation=1024, fixed AS+AV, original layouts,
FP16 storage, GPU FP32 accumulation, PIM FP16 lane accumulation.
GPU-PIM bandwidth stays 512 GB/s. One deterministic simulation per
condition/mode/batch; no measured device, error bars or statistical inference.
The original KV4096/B1 reference is exported separately, outside these bars.

Dagger, if present, retains the failed original GPU token-equivalence gate
while independent PIM FP16 replay matches bitwise. It does not claim equal
autoregressive outputs. n.r., if present, means not run; no zero timing is inferred.
Optional B8 decisions, actual memory samples and capacity evidence are retained
in the study, rather than silently reducing the KV reservation or model size.
"""
    caption=caption.replace("The x axis compares S=128 / GPU effective bandwidth 512 GB/s, S=512 / 512 GB/s,\nand S=128 / 256 GB/s;", "The configured condition(s): "+", ".join(
        f"S={c['input_length']} / GPU effective bandwidth {c['bandwidth_GBs']} GB/s" for c in cfg["conditions"])+";")
    caption=caption.replace("The original KV4096/B1 reference is exported separately, outside these bars.",
        "The additional KV4096 attempt was stopped outside the selected scope; its logs remain separate. No KV4096 results are plotted.")
    if resource:
        caption+="\nResource-limited outcome: only B1 and B2 have complete, numerically qualified pairs and are plotted. B4 GPU-only completed, but PAISE was terminated by the existing 768 MiB MemAvailable guard at the start of the second output step (exit 143). B8 was not started after this stop. No missing timing or component is interpolated or replaced by zero. The original campaign retains status stopped; resource-limit.json binds the stop evidence.\n"
    (out/"caption.md").write_text(caption)
    result=dict(status="complete_resource_limited" if resource else "complete",campaign_status=state["status"],resource_limit=resource,model="llama2_7b",pretrained=False,rows=rows,original_baseline=legacy,
        numerical=proofs,parameter_pairs=len(pairs),output_step_rows=len(steps),
        controls=cfg,optional_batch_decisions=decisions,
        source_plan_sha256=sha(study/"plan.json"),source_state_sha256=sha(study/"study.json"),
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),qa=qa,
        MI100_measured=False)
    dump(out/"summary.json",result)
    dump(out/"provenance.json",dict(argv=sys.argv,source_script_sha256=sha(Path(__file__)),
        common_plot_script_sha256=sha(ROOT/"scripts/plot_m1_publication.py"),
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        backend="Python/matplotlib",font="Liberation Sans",png_dpi=600,
        figure_contract=str(figure_contract),figure_contract_sha256=sha(figure_contract),
        dimensions_mm={"3d":[183 if len(cfg["conditions"])>1 else 120,112],"2d":[183 if len(cfg["conditions"])>1 else 120,72]},qa=qa,plotted_pairs=len(pairs),cuboids=3*len(pairs),
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file()}))
    print(json.dumps(dict(output=str(out),parameter_pairs=len(pairs),step_rows=len(steps),qa=qa)))
if __name__=="__main__":main()
