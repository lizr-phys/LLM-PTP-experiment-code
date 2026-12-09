#!/usr/bin/env python3
"""Show the frozen C layout on the longer matched trace and its native path."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    a=p.parse_args()
    proof=json.loads((a.study/"verified-c-tail128.json").read_text())
    extra=json.loads((a.study/"verified-c-tail-extension.json").read_text())
    assert proof["verified_equal_av_steps"]==128 and extra["prefix_32_native_av_bitwise"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300})
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    cases=[("fixed","Fixed","#396a9f","-"),("remap","One block/window","#b86138","-")]
    idle_path=a.study/"verified-c-tail128-idle.json"
    idle=json.loads(idle_path.read_text()) if idle_path.exists() else None
    if idle:
        assert idle["verified_equal_av_steps"]==128
        cases.append(("remap-idle","Fill prior idle window","#57816b","-."))
    for key,label,color,style in cases:
        data=rows(a.study/("c-tail-"+key)/"steps.csv")
        x=np.arange(len(data))+1
        whole=np.asarray([int(r["duration_ticks"]) for r in data])/1.2e6
        native=np.asarray([sum(int(r[k]) for k in ("v_update_ticks","av_ticks","mirror_ticks")) for r in data])/1.2e6
        q=idle["overall"]["remap"]["p99_us"] if key=="remap-idle" else proof["overall"][key]["p99_us"]
        ax[0].plot(x,whole,color=color,ls=style,lw=1.1,label=f"{label}, p99={q:.3f} us")
        ax[1].plot(x,native,color=color,ls=style,lw=1.1,label=label)
    for axis in ax:
        axis.axvspan(3.5,9.5,color="#79838d",alpha=.12)
        axis.axvline(9.5,color="#b86138",ls="--",lw=.8)
        if idle: axis.axvline(4.5,color="#57816b",ls="-.",lw=.8)
        axis.axvline(32.5,color="#79838d",ls=":",lw=.8)
        axis.legend(frameon=False,fontsize=8,loc="upper left")
    ax[0].set_ylabel("Matched trace latency (us)")
    ax[0].set_title("a  Frozen C layout: B8, S512, O128, capacity 1024",loc="left")
    ax[1].legend(frameon=False,fontsize=8,loc="upper right")
    ax[1].set_ylabel("Native V path latency (us)")
    ax[1].set_title("b  V update + AV + foreground mirror",loc="left")
    ax[1].set_xlabel("Decode step")
    ax[1].set_xticks([1,9,32,64,96,128])
    fig.text(.5,.015,"Layer-0 V is native; other GPU intervals are matched. Seed 7; deterministic paired trace.\n"
             "Four-step training; layout unchanged from the 32-step test. Dotted line marks the 96 new steps.",
             ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.07,1,1))
    out=a.study/"figures/c-tail128"
    for suffix in (".png",".pdf",".svg"):
        fig.savefig(out.with_suffix(suffix),bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__": main()
