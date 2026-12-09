#!/usr/bin/env python3
"""Render reviewer ablation evidence from the verified numerical tables."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_reviewer_ablation_profiles import sha


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study, data, out = args.study, args.analysis, args.output
    out.mkdir(exist_ok=False)
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 8,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    arms = read_csv(data/"arms.csv")
    effects = read_csv(data/"effects.csv")
    keys = ["static-dla", "atu", "atu-feedback", "atu-remap", "full"]
    names = ["Static DLA", "ATU", "ATU + feedback", "ATU + remap", "All enabled"]
    colors = ["#a2a9b2", "#376586", "#729db6", "#c68d65", "#1b465e"]
    table = {(r["condition"], int(r["batch"]), r["arm"]): r for r in arms}

    def row(condition, batch, key):
        return table[(condition, batch, key)]

    def value(condition, batch, key):
        return float(row(condition,batch,key)["decode_ms"])

    exports = []

    def save(fig, stem):
        for ext in ("png", "pdf", "svg"):
            path = out/(stem+"."+ext)
            fig.savefig(path, dpi=600 if ext == "png" else None)
            exports.append(dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size))
        plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.8),
                                 gridspec_kw={"width_ratios": [1.38, 1]})
    centers = np.arange(3)
    width = .145
    for i, (key, name, color) in enumerate(zip(keys, names, colors, strict=True)):
        times = [value("main", batch, key) for batch in (1, 4, 8)]
        ax.bar(centers+(i-2)*width, times, width*.94, color=color, label=name)
    ax.set(xticks=centers, xticklabels=["B1", "B4", "B8"], ylabel="Decode latency (ms)")
    ax.set_title("a   Independent prediction", loc="left", fontweight="bold", fontsize=9)
    ax.legend(loc="upper left", ncol=2, fontsize=7, columnspacing=1.1, handlelength=1.3)
    ax.set_ylim(0, max(value("main",b,k) for b in (1,4,8) for k in keys)*1.45)
    totals = [value("stress", 8, key) for key in keys]
    bx.barh(list(reversed(names)), list(reversed(totals)), color=list(reversed(colors)),
            height=.55)
    for y, val in enumerate(reversed(totals)):
        bx.text(val+.22, y, f"{val:.3f}", va="center", fontsize=7)
    bx.set(xlabel="Decode latency (ms)", xlim=(0, max(totals)*1.21))
    bx.set_title("b   B8 prediction stress", loc="left", fontweight="bold", fontsize=9)
    fig.text(.085,.075,"GPT-2 small, S512, 16 generated steps, KV1024. Serial resource estimates.",fontsize=7)
    fig.text(.085,.04,"Panel b applies the registered -99% PIM prediction bias. Remap uses a bank-preserving copy.",
             fontsize=7)
    fig.subplots_adjust(left=.085, right=.98, top=.87, bottom=.235, wspace=.56)
    save(fig,"reviewer-ablation")

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.2, 3.3),
                                      gridspec_kw={"width_ratios":[1.05,1.25,1]})
    audit = json.loads((study/"atu-pipeline-sensitivity.json").read_text())
    base = value("stress",8,"static-dla")
    streamed = value("stress",8,"atu")
    origin = value("stress",8,"original-atu")
    direct = audit["fixed_property_case"]["direct_projected_decode_ms"]
    vals = [base, origin, streamed, direct]
    labels = ["DLA", "Initial\nATU", "Streamed\nATU", "Direct\nprojection"]
    rects = ax.bar(np.arange(4), vals, color=["#a2a9b2","#b6c9d7","#376586","#376586"],
                   width=.7)
    rects[-1].set_hatch("///")
    rects[-1].set_edgecolor("white")
    for i, val in enumerate(vals):
        ax.text(i, val+.25, f"{val:.2f}", ha="center", fontsize=7)
    ax.set(xticks=np.arange(4), xticklabels=labels, ylim=(0, max(vals)*1.19),
           ylabel="Decode latency (ms)")
    ax.tick_params(axis="x", labelsize=6.4)
    ax.set_title("a   Fixed placement", loc="left", fontweight="bold", fontsize=9)

    selected = row("stress",8,"atu-feedback")
    trace = read_csv(Path(selected["source"])/"decisions.csv")
    for operator, color, label in (("attention_scores","#376586","AS"),
                                   ("attention_values","#bd8059","AV")):
        arr = [r for r in trace if r["operator"] == operator and int(r["layer"]) == 0]
        step = [int(r["token"])+1 for r in arr]
        y = [float(r["eta_before"])*float(r["predicted_pim_ticks"])/float(r["gpu_ticks"])
             for r in arr]
        bx.plot(step,y,color=color,label=label,lw=1.6)
    bx.axhline(1,color="#7d7d7d",lw=.8,ls="--")
    bx.set(xlabel="Generated step",ylabel=r"$\eta P_0/G$",xticks=[1,4,8,12,16],ylim=(0,1.58))
    bx.legend(loc="upper left",fontsize=7)
    bx.set_title("b   B8 feedback",loc="left",fontweight="bold",fontsize=9)

    c_effects = [e for e in effects if e["condition"] == "main" and e["mechanism"] == "C with A"]
    c_effects.sort(key=lambda r: int(r["batch"]))
    labels = [f'B{r["batch"]}' for r in c_effects] + ["B8\nstress"]
    costs = [-float(r["saving_us"]) for r in c_effects]
    costs.append(float(row("stress",8,"full")["c_cost_us"]))
    cx.bar(np.arange(4),costs,color="#c68d65",width=.65)
    for i, val in enumerate(costs):
        cx.text(i,val+.04,f"{val:.2f}",ha="center",fontsize=7)
    cx.set(xticks=np.arange(4),xticklabels=labels,ylabel="Added time (µs)",
           ylim=(0,max(costs)*1.29))
    cx.set_title("c   One-grain copy",loc="left",fontweight="bold",fontsize=9)
    fig.text(.085,.075,"Panels a and b use B8 stress. Hatched bar uses a direct-issue resource projection.",fontsize=7)
    fig.text(.085,.04,"Panel c includes copy, foreground writes and table control. All costs remain on the serial path.",
             fontsize=7)
    fig.subplots_adjust(left=.085,right=.98,top=.855,bottom=.24,wspace=.66)
    save(fig,"mechanism-costs")

    manifest = dict(
        scope="Matched prototype ablations and controlled stress",
        source_hashes={str(p):sha(p) for p in
                       (data/"arms.csv",data/"effects.csv",study/"atu-pipeline-sensitivity.json",
                        Path(selected["source"])/"decisions.csv")},
        files=exports, validation="computed from the result tables",
        uncertainty="Single deterministic trajectory per condition. No sampling error bars.",
    )
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Exported {len(exports)} figure files",flush=True)


if __name__ == "__main__":
    main()
