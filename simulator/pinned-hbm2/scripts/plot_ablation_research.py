#!/usr/bin/env python3
"""Python-only publication discussion figures with explicit evidence boundaries."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);p.add_argument("--out-dir");a=p.parse_args()
    s=Path(a.study);contract=read(s/"figure-contract.json");assert isinstance(contract,dict) and contract["backend"].startswith("Python")
    out=Path(a.out_dir) if a.out_dir else s/"figures";out.mkdir(exist_ok=False)
    joint=read(s/"joint-01/analysis/validation.json");A=read(s/"A-resource-audit-01/report.json")
    B=read(s/"B-rule-audit-01/report.json");host=read(s/"B-host-control-qualified-01/report.json")
    c1=read(s/"c-fixture-01/analysis/validation.json");c2=read(s/"c-fixture-02/analysis/validation.json")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","DejaVu Sans"],
        "font.size":8,"axes.titlesize":9,"axes.labelsize":8.5,"axes.linewidth":.7,
        "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,
        "legend.frameon":False})
    exports=[]
    def save(fig,name):
        for ext in ("png","pdf","svg"):
            path=out/(name+"."+ext);fig.savefig(path,dpi=600,facecolor="white")
            exports.append({"path":str(path),"sha256":sha(path),"bytes":path.stat().st_size})
        plt.close(fig)
    colors=["#587D9C","#A7ADB4","#87A7A0","#C59A79"]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.8))
    labels=["All three\nprototypes","No A","No B","No C"];jrows=joint["rows"]
    for ax,field,title in zip(axes,("decode_device_ms","init_plus_decode_ms"),
        ("a  Decode window: conditional ablation","b  K/V setup + decode")):
        values=[r[field] for r in jrows];bars=ax.bar(np.arange(4),values,color=colors,width=.65)
        ax.set_xticks(np.arange(4),labels);ax.set_ylabel("Device resource estimate (ms)")
        ax.set_ylim(0,max(values)*1.2);ax.set_title(title,loc="left",fontweight="bold",fontsize=8.7)
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v+.09,f"{v:.5f}",ha="center",fontsize=7)
    fig.subplots_adjust(left=.09,right=.98,bottom=.24,top=.86,wspace=.34)
    fig.text(.09,.105,"GPT-2 B1, S128/O16, seed 7, KV1024; all attention on GPU, zero PIM feedback observations.",fontsize=7)
    fig.text(.09,.055,"C is a forced channel/bank-preserving fixture. These are prototype effects, not paper-layout gains.",fontsize=7)
    fig.text(.09,.012,"One deterministic run per arm; no error bars. Sampler included once; host/driver latency outside boundary.",fontsize=6.8)
    save(fig,"joint-prototype-ablation")
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.05),gridspec_kw={"width_ratios":[1.3,1]})
    points=["B1_GPU_attention","B4_GPU_attention","B1_fixed_PIM"]
    designs=["declared_nominal","router_only_hypothesis","router_and_buffer_hypothesis"]
    selected={r["point"]+"|"+r["design"]:r for r in A["rows"]}
    x=np.arange(3);w=.19
    soft=[selected[k+"|declared_nominal"]["software_prep_ms"] for k in points]
    axes[0].bar(x-1.5*w,soft,w,color="#A7ADB4",label="Software")
    for i,(d,label,color) in enumerate(zip(designs,["ATU16 / buffer64","ATU64 / buffer64","ATU64 / buffer256"],[colors[0],colors[2],colors[3]])):
        axes[0].bar(x+(i-.5)*w,[selected[k+"|"+d]["reconstructed_A_prep_ms"] for k in points],w,color=color,label=label)
    axes[0].set_xticks(x,["B1 / GPU\nattention","B4 / GPU\nattention","B1 / fixed\nPIM"])
    axes[0].set_ylabel("Preparation resource cost (ms)");axes[0].set_ylim(0,1.3)
    axes[0].set_title("a  A throughput hypotheses",loc="left",fontweight="bold")
    axes[0].legend(fontsize=6.6,ncol=2,loc="upper left")
    capacity={v["point"]:v for v in A["checks"]};xx=np.arange(2)
    for i,(key,label,color) in enumerate((("SRAM_32B_grain_bytes","32B grain",colors[3]),("SRAM_16KiB_grain_bytes","16KiB grain",colors[0]))):
        axes[1].bar(xx+(i-.5)*.3,[capacity[k][key]/2**20 for k in points[:2]],.3,color=color,label=label)
    axes[1].axhline(1,ls="--",lw=.8,color="#6B5551");axes[1].text(.46,1.17,"1MiB budget",fontsize=7,color="#6B5551")
    axes[1].set_yscale("log");axes[1].set_ylim(.05,500);axes[1].set_xticks(xx,["B1","B4"])
    axes[1].set_ylabel("Two tables + buffer (MiB; log)")
    axes[1].set_title("b  Active-KV map SRAM fit",loc="left",fontweight="bold");axes[1].legend(fontsize=7,loc="upper left")
    fig.subplots_adjust(left=.09,right=.98,bottom=.26,top=.86,wspace=.43)
    fig.text(.09,.12,"ATU units: FP16 lanes/cycle; buffer: bytes/cycle. Nominal is 16/64; wider designs are hypotheses.",fontsize=7)
    fig.text(.09,.07,"Identical work and locked placements; alternatives are resource re-estimates, not hardware measurements.",fontsize=6.8)
    fig.text(.09,.02,"Active-KV map only: 16B entries, two copies, 64KiB buffer. Global 32GiB coverage would need 64.06MiB.",fontsize=6.8)
    save(fig,"A-resource-requirements")
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.2),gridspec_kw={"width_ratios":[1.1,1.2]})
    conditions=["underestimate_stress","GPU_no_observation","correction_without_placement_change"]
    rules=["static","prose_multiply","algorithm1_subtract","r2c2_native_history_plus_control_model"]
    rulelabels=["Static","Prose","Algorithm 1","R2C2 trace"]
    for i,(rule,label,color) in enumerate(zip(rules,rulelabels,colors)):
        vals=[]
        for point in conditions:
            base=next(v["with_control_us"] for v in B["rows"] if v["point"]==point and v["rule"]=="static")
            val=next(v["with_control_us"] for v in B["rows"] if v["point"]==point and v["rule"]==rule)
            vals.append(base/val)
        axes[0].bar(np.arange(3)+(i-1.5)*.18,vals,.18,color=color,label=label)
    axes[0].axhline(1,ls="--",color="#6B5551",lw=.7);axes[0].set_ylim(0,2.65)
    axes[0].set_xticks(np.arange(3),["C128\nbias -99%","C512\nbias +20%","C1024\nbias +20%"])
    axes[0].set_ylabel("AS/AV block-time model speedup")
    axes[0].set_title("a  Feedback rules are distinct",loc="left",fontweight="bold")
    axes[0].text(.025,.95,f"Stress point + historical CPU control:\n{host['serial_block_speedup_point_estimate']:.3f}x; device block alone 1.794x",
        transform=axes[0].transAxes,va="top",fontsize=7,bbox=dict(facecolor="white",edgecolor="none",pad=2))
    with (s/"B-rule-audit-01/decisions.csv").open() as f:dec=list(csv.DictReader(f))
    mat=[];names=[]
    for rule,label in zip(["static","prose_multiply","algorithm1_subtract","r2c2_per_call"],["Static","Prose","Alg.1","R2C2"]):
        for op in ("AS","AV"):
            cells=sorted([v for v in dec if v["point"]=="underestimate_stress" and v["rule"]==rule and v["operator"]==op],key=lambda v:int(v["step"]))
            mat.append([int(v["resource"]=="pim") for v in cells]);names.append(label+" "+op)
    axes[1].imshow(np.asarray(mat),aspect="auto",interpolation="nearest",cmap=ListedColormap(["#D4D8DC","#587D9C"]),vmin=0,vmax=1)
    axes[1].set_yticks(np.arange(8),names,fontsize=7);axes[1].set_xticks([0,7,15,23,31],[1,8,16,24,32])
    axes[1].set_xlabel("Normal task index (not generated tokens)")
    axes[1].set_title("b  Stress-point decision sequences",loc="left",fontweight="bold")
    axes[1].text(0,-.23,"Blue: PIM   Gray: GPU",transform=axes[1].transAxes,fontsize=7)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc="upper center",bbox_to_anchor=(.5,.99),fontsize=7)
    fig.subplots_adjust(left=.09,right=.98,bottom=.27,top=.80,wspace=.48)
    fig.text(.09,.105,"B8 fixed-context, single-layer AS/Softmax/AV sources. No full-LLM speedup or final paper rule is claimed.",fontsize=6.8)
    fig.text(.09,.06,"Native PIM history + GPU/control resource models. CPU-cost scenario is qualified only at the stress point.",fontsize=6.8)
    fig.text(.09,.015,"R2C2 decisions reproduce native history; other rules are replays. Historical biases are controlled tests.",fontsize=6.8)
    save(fig,"B-rule-and-activation")
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.9))
    v0=c1["rows"][0];v1=c1["rows"][1];v2=c2["rows"][1]
    vals=[v0["decode_device_ms"],v1["decode_device_ms"],v2["decode_device_ms"]]
    bars=axes[0].bar(np.arange(3),vals,color=[colors[1],colors[3],colors[0]],width=.65)
    axes[0].set_xticks(np.arange(3),["C off","Word\nlookup","Chunk\ncache"])
    axes[0].set_ylim(0,max(vals)*1.18);axes[0].set_ylabel("Complete 16-step device estimate (ms)")
    axes[0].set_title("a  Fixed-PIM companion total",loc="left",fontweight="bold")
    for bar,v in zip(bars,vals):axes[0].text(bar.get_x()+bar.get_width()/2,v+.1,f"{v:.5f}",ha="center",fontsize=7)
    categories=[("remap_build_us","Build","#B5BCC3"),("migration_us","Copy","#587D9C"),
                ("shadow_update_us","Shadow writes","#C59A79"),("remap_sync_us","Control / lookup","#91AAA2")]
    bottom=np.zeros(2)
    for key,label,color in categories:
        val=np.array([v1[key],v2[key]])
        axes[1].bar([0,1],val,bottom=bottom,color=color,label=label,width=.55);bottom+=val
    axes[1].set_xticks([0,1],["Word lookup\n1031 lookups","Chunk cache\n23 lookups"])
    axes[1].set_ylim(0,3.4);axes[1].set_ylabel("Incremental C cost (us)")
    axes[1].set_title("b  Same bytes, fewer lookups",loc="left",fontweight="bold")
    for i,v in enumerate(bottom):axes[1].text(i,v+.06,f"{v:.3f}",ha="center",fontsize=7)
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc="lower center",bbox_to_anchor=(.5,.145),fontsize=7)
    fig.subplots_adjust(left=.09,right=.98,bottom=.30,top=.86,wspace=.34)
    fig.text(.09,.10,"16KiB copied each direction, 3584B mirrored, one switch; all numerical arrays remain bitwise identical.",fontsize=6.8)
    fig.text(.09,.055,"Serialized resource model; bank/channel distribution unchanged. This is not the user's paper/M3 layout.",fontsize=6.8)
    fig.text(.09,.012,"Seed7, B1, S128/O16, KV1024. Only lookup operations change; lookup latency is never reduced.",fontsize=6.8)
    save(fig,"C-migration-accounting")
    manifest=dict(status="rendered_pending_visual_QA",exports=exports,backend="Python/matplotlib",
        contract_sha256=sha(s/"figure-contract.json"),source_sha256=sha(__file__),
        inputs={str(p):sha(p) for p in (s/"joint-01/analysis/summary.csv",s/"A-resource-audit-01/report.json",
            s/"B-rule-audit-01/report.json",s/"B-rule-audit-01/decisions.csv",s/"B-host-control-qualified-01/report.json",
            s/"c-fixture-01/analysis/validation.json",s/"c-fixture-02/analysis/validation.json")})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"status":manifest["status"],"exports":len(exports)}))
    return 0
if __name__=="__main__":raise SystemExit(main())
