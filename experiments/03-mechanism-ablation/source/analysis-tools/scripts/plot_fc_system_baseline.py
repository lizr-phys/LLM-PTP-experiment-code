#!/usr/bin/env python3
"""Plot the verified B1 system comparison and its complete FC call paths."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=json.loads(a.proof.read_text())
    if not result["numerical_native_pair"]["bitwise_all"]: raise ValueError("Unvalidated native pair")
    groups=result["groups"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","savefig.dpi":300})
    fig,axes=plt.subplots(1,2,figsize=(9,3.9))
    labels=["GPU-only","PAISE","ATU + feedback"]
    colors=["#79838d","#396a9f","#b86138"]
    keys=["gpu","dla","ptp"]
    values=[groups[k]["decode_ms"] for k in keys]
    axes[0].bar(np.arange(3),values,color=colors)
    axes[0].set_xticks(np.arange(3),labels)
    axes[0].set_ylabel("Decode latency (ms)")
    axes[0].set_ylim(0,max(values)*1.18)
    axes[0].set_title("a  Full model: B1, S512, O16",loc="left")
    for i,value in enumerate(values):
        axes[0].text(i,value+max(values)*.025,f"{value:.4f}",ha="center",fontsize=9)
    x=np.arange(2)
    width=.24
    max_y=0
    for i,(key,label,color) in enumerate(zip(keys,labels,colors)):
        y=[groups[key]["per_call_path_us"][op] for op in ("qkv","ffn_up")]
        max_y=max(max_y,max(y))
        bars=axes[1].bar(x+(i-1)*width,y,width,color=color,label=label)
        for bar,value in zip(bars,y):
            axes[1].text(bar.get_x()+bar.get_width()/2,value+.06,f"{value:.2f}",ha="center",fontsize=8)
    axes[1].set_xticks(x,["QKV","FFN-up"])
    axes[1].set_ylim(0,max_y*1.28)
    axes[1].set_ylabel("Complete call latency (us)")
    axes[1].set_title("b  Native compute, adaptation and return",loc="left")
    axes[1].legend(frameon=False,fontsize=8,loc="upper left")
    fig.text(.5,.015,"Deterministic paired run; 16 decode steps. C has no resident PIM KV to remap. Feedback rule is provisional.",
             ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1))
    for suffix in (".png",".pdf",".svg"):
        fig.savefig(a.output.with_suffix(suffix),bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__": main()
