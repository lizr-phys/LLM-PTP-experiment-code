#!/usr/bin/env python3
"""Plot verified native ablation data with the project's existing Python backend."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#396a9f"
ORANGE = "#b86138"
GRAY = "#79838d"
GREEN = "#57816b"


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text())


def plot(study, output, joint_name):
    summary = read(study/"verified-reproduction.json")
    joint = read(study/joint_name)
    arms = joint["arms"]
    if not all(row["bitwise_all"] for row in joint["numerical"].values()):
        raise ValueError("The plotted ablation is not bitwise validated")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"savefig.dpi":300})
    output.mkdir(exist_ok=True)

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(output/(name+".png"),bbox_inches="tight")
        fig.savefig(output/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(1,2,figsize=(9,3.6))
    values = [summary["groups"][name]["decode_ms"] for name in ("gpu-s768","paise-auto-s768")]
    values.append(arms["full"]["decode_ms"])
    ax[0].bar(["GPU-only","PAISE","Full"],values,color=[GRAY,BLUE,ORANGE])
    ax[0].set_ylabel("Decode latency (ms)")
    ax[0].set_title("GPT-2, B8, S768, O16")
    for i,value in enumerate(values):
        ax[0].text(i,value+.06,f"{value:.4f}",ha="center",fontsize=9)
    names=["full","no_a","no_b","no_c"]
    values=[arms[name]["decode_ms"] for name in names]
    ax[1].bar(["Full","-A","-B","-C"],values,color=[ORANGE,BLUE,GREEN,GRAY])
    ax[1].set_ylabel("Decode latency (ms)")
    ax[1].set_title("One mechanism disabled per arm")
    for i,value in enumerate(values):
        ax[1].text(i,value+.06,f"{value:.4f}",ha="center",fontsize=9)
    for axis in ax:
        axis.set_ylim(0,max(values)*1.13)
    finish(fig,"system-and-ablation")

    rows=summary["fig8_counterparts"]
    boundaries=read(study/"fig8-counterparts/boundary-sensitivity.json")
    context=np.asarray([int(row["context"]) for row in rows])
    fig,ax=plt.subplots(1,2,figsize=(9,3.6))
    for key,label,color in (("atu_norm","ATU",ORANGE),("dla_norm","DLA",BLUE)):
        ax[0].plot(context,[float(row[key]) for row in rows],"o-",color=color,label=label)
        selected=[row for row in boundaries if row["scope"]=="query_to_result_link"]
        ax[1].plot(context,[row[key] for row in selected],"o-",color=color,label="Study "+label)
        paper="manuscript_"+key
        ax[1].plot(context,[float(row[paper]) for row in rows],"s--",color=color,alpha=.65,
                   label="Manuscript "+label)
    for axis in ax:
        axis.axhline(1,color=GRAY,linewidth=.8)
        axis.set_xticks(context)
        axis.set_xlabel("Context length")
        axis.set_ylabel("Time / Direct")
        axis.legend(fontsize=8,frameon=False)
    ax[0].set_title("Last ingress word ready")
    ax[1].set_title("Complete query to returned result")
    finish(fig,"atu-boundaries")

    full_path=Path(arms["full"]["path"])
    feedback=records(full_path/"feedback.csv")
    samples={}
    for row in feedback:
        samples.setdefault(int(row["token"]),[]).append(row)
    steps=np.asarray(sorted(samples))+1
    low=[min(float(r["eta_after"]) for r in samples[i-1]) for i in steps]
    high=[max(float(r["eta_after"]) for r in samples[i-1]) for i in steps]
    center=[np.median([float(r["eta_after"]) for r in samples[i-1]]) for i in steps]
    relative=[max(abs(float(r["corrected_incentive_ticks"])-float(r["static_incentive_ticks"]))
                  /abs(float(r["static_incentive_ticks"]))*1e6 for r in samples[i-1])
              for i in steps]
    fig,ax=plt.subplots(1,2,figsize=(9,3.6))
    ax[0].fill_between(steps,low,high,color=BLUE,alpha=.18,label="Layer range")
    ax[0].plot(steps,center,"o-",color=BLUE,label="Layer median")
    ax[0].axhline(1,color=GRAY,linewidth=.8)
    ax[0].set_xlabel("Decode step")
    ax[0].set_ylabel("Feedback coefficient eta")
    ax[0].set_title("Measured PIM feedback")
    ax[0].legend(frameon=False,fontsize=8)
    ax[1].plot(steps,relative,"o-",color=ORANGE)
    ax[1].set_xlabel("Decode step")
    ax[1].set_ylabel("Largest absolute score correction (ppm)")
    switches=arms["full"]["feedback"]["gpu_switch_calls"]
    ax[1].set_title(f"Placement switches to GPU = {switches}")
    finish(fig,"feedback-observations")

    fixed_path=Path(arms["no_c"]["path"])
    fixed_step=records(fixed_path/"tokens.csv")
    moved_step=records(full_path/"tokens.csv")
    k_fixed=records(fixed_path/"key-bank-events.csv")
    k_moved=records(full_path/"key-bank-events.csv")
    v_fixed=records(study/"c-fixed-live/steps.csv")
    v_moved=records(study/"c-remap-live-prefix/steps.csv")
    fig,ax=plt.subplots(2,2,figsize=(9,6.3))
    for dataset,label,color in ((fixed_step,"Fixed",BLUE),(moved_step,"Remap",ORANGE)):
        ax[0,0].plot(np.arange(len(dataset))+1,
                     [int(r["duration_ticks"])/1.2e6 for r in dataset],
                     "o-",markersize=3,color=color,label=label)
    for dataset,label,color in ((k_fixed,"Fixed",BLUE),(k_moved,"Remap",ORANGE)):
        foreground=[r for r in dataset if r["phase"]=="foreground_k"]
        peak=[max(int(r["peak_channel"]) for r in foreground if int(r["step"])==i)
              for i in range(16)]
        ax[1,0].plot(np.arange(16)+1,peak,"o-",markersize=3,color=color,label=label)
    for dataset,label,color in ((v_fixed,"Fixed",BLUE),(v_moved,"Remap",ORANGE)):
        x=np.arange(len(dataset))+1
        ax[0,1].plot(x,[int(r["duration_ticks"])/1.2e6 for r in dataset],
                     "o-",markersize=2,color=color,label=label)
        ax[1,1].plot(x,[int(r["max_channel_requests"]) for r in dataset],
                     "o-",markersize=2,color=color,label=label)
    ax[0,0].set_title("Full-model K remap, S768, O16")
    ax[0,1].set_title("Layer-0 V trace counterpart, S512, O32")
    for axis in ax[0]:
        axis.set_ylabel("Decode step latency (us)")
        axis.legend(frameon=False,fontsize=8)
    ax[1,0].set_ylabel("Peak K writes/channel/call")
    ax[1,1].set_ylabel("Peak V requests/channel/call")
    key_commit=arms["full"]["c_validation"]["commit_after_step"]+1
    for col,commit in ((0,key_commit),(1,9)):
        for axis in ax[:,col]:
            axis.axvspan(3.5,commit+.5,color=GRAY,alpha=.12)
            axis.axvline(commit+.5,color=GRAY,linewidth=.8,linestyle="--")
            axis.set_xlabel("Decode step")
    finish(fig,"remap-latency-and-bank-traffic")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--joint",default="verified-joint-native.json")
    args=parser.parse_args()
    plot(args.study.resolve(),args.output.resolve(),args.joint)


if __name__=="__main__":
    main()

