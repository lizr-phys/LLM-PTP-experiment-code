#!/usr/bin/env python3
"""English publication figures from the existing audited M1 grid; no simulation."""
import argparse, csv, datetime, hashlib, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Patch
from matplotlib.text import Text
from mpl_toolkits.mplot3d.art3d import Text3D

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=(("A",128,512),("S",512,512),("W",128,256))
BATCHES=(1,2,4,8)
PARTS=(("standalone_layout_ms","Layout preparation","#547DA5"),
       ("fused_output_ms","Fused reduction + layout","#C66D65"),
       ("fused_masked_update_ms","Fused masked merge","#D8BF70"))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def inside(path):
    value=Path(path)
    if not value.is_absolute(): value=ROOT/value
    value=value.resolve();value.relative_to(ROOT)
    return value

def configure():
    available={f.name for f in font_manager.fontManager.ttflist}
    if "Liberation Sans" not in available: raise RuntimeError("Existing Liberation Sans font required; no installation performed")
    plt.rcParams.update({"font.family":"Liberation Sans","font.size":8.2,"axes.labelsize":9,
        "axes.titlesize":9,"axes.linewidth":.65,"text.color":"#202020","axes.labelcolor":"#202020",
        "xtick.color":"#303030","ytick.color":"#303030","xtick.labelsize":8.2,"ytick.labelsize":8.2,
        "xtick.major.width":.65,"ytick.major.width":.65,"legend.fontsize":8.2,"legend.frameon":False,
        "svg.fonttype":"none","pdf.fonttype":42,"axes.unicode_minus":False,"savefig.facecolor":"white"})

def legend(fig):
    handles=[Patch(facecolor=c,edgecolor="#353535",linewidth=.45,label=label) for _,label,c in PARTS]
    return fig.legend(handles=handles,ncol=3,loc="upper center",bbox_to_anchor=(.5,.995),
        handlelength=1.25,handleheight=.9,handletextpad=.55,columnspacing=1.45,borderaxespad=.3)

def values(row):
    return [100*row[key]/row["decode_ms"] for key,_,_ in PARTS]

def cuboids(rows):
    fig=plt.figure(figsize=(183/25.4,112/25.4),facecolor="white")
    ax=fig.add_axes((-.035,.14,1.01,.79),projection="3d",proj_type="ortho")
    xs=[];ys=[];zs=[];hs=[];facecolors=[]
    width=.56;depth=.58
    for i,(condition,_,_) in enumerate(CONDITIONS):
        for j,batch in enumerate(BATCHES):
            row=rows[condition,batch];bottom=0
            for height,(_,_,colour) in zip(values(row),PARTS):
                xs.append(i*1.50-width/2);ys.append(j*1.10-depth/2);zs.append(bottom);hs.append(height)
                rgb=np.array(colors.to_rgb(colour))
                # bar3d face order: -Z, +Z, -Y, +Y, -X, +X.
                facecolors.extend([tuple(rgb*.86),tuple(rgb+(1-rgb)*.18),tuple(rgb),
                                   tuple(rgb*.94),tuple(rgb*.96),tuple(rgb*.86)])
                bottom+=height
            label=f"{bottom:.2f}"+("" if row["gpu_tokens_equal"] else "\u2020")
            ax.text(i*1.50,j*1.10,bottom+.85,label,ha="center",va="bottom",fontsize=8,
                color="#202020")
    bars=ax.bar3d(xs,ys,zs,width,depth,hs,color=facecolors,shade=False,
             edgecolor="#3B3B3B",linewidth=.30,zsort="average")
    bars.set_clip_on(False)
    ax.set(xlim=(-.55,3.55),ylim=(-.55,3.85),zlim=(0,33))
    ax.set_xticks([0,1.50,3.0],[f"S = {s}\n{bw} GB/s" for _,s,bw in CONDITIONS])
    ax.set_yticks([j*1.10 for j in range(4)],[str(b) for b in BATCHES])
    ax.set_zticks([0,10,20,30])
    ax.tick_params(axis="x",pad=0,labelsize=8.2)
    ax.tick_params(axis="y",pad=-1,labelsize=8.2)
    ax.tick_params(axis="z",pad=0,labelsize=8)
    ax.set_xlabel("Initial context / GPU bandwidth",labelpad=11,fontsize=9)
    ax.set_ylabel("Batch size",labelpad=5,fontsize=9)
    ax.set_zlabel("")
    ax.set_box_aspect((3.9,3.15,2.25),zoom=1.27)
    ax.view_init(elev=24,azim=-58)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_color("#333333");axis.line.set_linewidth(.65)
        axis._axinfo["tick"]["linewidth"]={True:.6,False:.5}
    ax.xaxis._axinfo["grid"]["linewidth"]=0
    ax.yaxis._axinfo["grid"]["linewidth"]=0
    ax.zaxis._axinfo["grid"].update(color="#DEDEDE",linewidth=.45,linestyle="-")
    fig.text(.055,.907,"GPT-2",weight="bold",fontsize=9)
    fig.text(.89,.55,"Share of PAISE decode (%)",rotation=90,va="center",ha="center",fontsize=9)
    legend(fig)
    fig.text(.5,.024,"\u2020 GPU/PIM token divergence; independent FP16 replay matches.",
             ha="center",fontsize=7,color="#444444")
    return fig

def planar(rows):
    fig,axes=plt.subplots(1,3,figsize=(183/25.4,72/25.4),sharey=True)
    fig.subplots_adjust(left=.078,right=.99,bottom=.245,top=.77,wspace=.18)
    for i,(ax,(condition,context,bw)) in enumerate(zip(axes,CONDITIONS)):
        bottom=np.zeros(4);rs=[rows[condition,b] for b in BATCHES]
        for k,(_,_,colour) in enumerate(PARTS):
            h=np.array([values(r)[k] for r in rs])
            ax.bar(np.arange(4),h,bottom=bottom,width=.62,color=colour,
                   edgecolor="#FFFFFF",linewidth=.45,zorder=3)
            bottom+=h
        for j,total in enumerate(bottom):
            ax.text(j,total+.65,f"{total:.2f}"+("" if rs[j]["gpu_tokens_equal"] else "\u2020"),
                    ha="center",fontsize=8)
        ax.set(xlim=(-.55,3.55),ylim=(0,33),xticks=range(4),xticklabels=[str(b) for b in BATCHES],yticks=[0,10,20,30])
        ax.set_title(f"S = {context}, {bw} GB/s",pad=7,fontsize=9)
        ax.text(-.02,1.10,chr(97+i),transform=ax.transAxes,fontweight="bold",fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out",length=2.7,pad=3)
        ax.grid(axis="y",color="#E1E1E1",linewidth=.45,zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of PAISE decode (%)",labelpad=6)
    fig.supxlabel("Batch size",y=.112,fontsize=9)
    legend(fig)
    fig.text(.5,.023,"\u2020 GPU/PIM token divergence; independent FP16 replay matches.",
             ha="center",fontsize=7,color="#444444")
    return fig

def save(fig,out,name,preview):
    fig.canvas.draw()
    bounds=[]
    w,h=fig.canvas.get_width_height()
    for t in fig.findobj(Text):
        if isinstance(t,Text3D) or not t.get_visible() or not t.get_text():continue
        box=t.get_window_extent(fig.canvas.get_renderer())
        if box.x0<-.5 or box.y0<-.5 or box.x1>w+.5 or box.y1>h+.5:
            bounds.append(dict(text=t.get_text(),bounds=[float(x) for x in box.bounds]))
    for ext in (("png",) if preview else ("png","pdf","svg")):
        fig.savefig(out/(name+"."+ext),dpi=600,facecolor="white")
    plt.close(fig)
    return bounds

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",default="results/m1-grid-20261022-v2/analysis/summary.json")
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    if sys.platform!="linux":raise RuntimeError("Run in the Ubuntu authority checkout")
    source=inside(args.source);source_hash=sha(source)
    data=json.loads(source.read_text());assert len(data["rows"])==24
    rows={(r["condition"],r["batch"]):r for r in data["rows"] if r["mode"]=="paise"}
    assert set(rows)=={(c,b) for c,_,_ in CONDITIONS for b in BATCHES}
    for c,context,bw in CONDITIONS:
        for b in BATCHES:
            r=rows[c,b]
            assert (r["input_length"],r["bandwidth_GBs"],r["gpu_pim_bandwidth_GBs"],r["batch"])==(context,bw,512,b)
            assert math.isclose(sum(values(r)),100*r["broad_gpu_adaptation_fraction"],abs_tol=1e-12)
    assert {(c,b) for (c,b),r in rows.items() if not r["gpu_tokens_equal"]}=={("S",4),("S",8)}
    assert all(p["reference_sha256"]==sha(p["reference"]) and json.loads(Path(p["reference"]).read_text())["status"]=="matched" for p in data["numerical"])
    historical=dict(data["preserved_figures_sha256"])
    historical.update({str(f):sha(f) for f in source.parent.iterdir() if f.suffix in (".png",".pdf",".svg")})
    out=inside(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    configure()
    qa={}
    qa["3d_text_overflow"]=save(cuboids(rows),out,"m1-cuboids-en",args.preview)
    qa["2d_text_overflow"]=save(planar(rows),out,"m1-breakdown-en",args.preview)
    exported=[]
    for c,context,bw in CONDITIONS:
        for b in BATCHES:
            r=rows[c,b];parts=values(r)
            exported.append(dict(condition=c,initial_context_tokens=context,gpu_bandwidth_GBs=bw,
                gpu_pim_bandwidth_GBs=512,batch=b,paise_decode_ms=r["decode_ms"],
                layout_preparation_ms=r[PARTS[0][0]],fused_reduction_layout_ms=r[PARTS[1][0]],
                fused_masked_merge_ms=r[PARTS[2][0]],layout_preparation_percent=parts[0],
                fused_reduction_layout_percent=parts[1],fused_masked_merge_percent=parts[2],
                total_percent=sum(parts),gpu_tokens_equal=r["gpu_tokens_equal"],
                original_gpu_comparison_passed=r["original_gpu_comparison_passed"],pim_reference_bitwise_matched=True))
    with (out/"source-data.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(exported[0]));writer.writeheader();writer.writerows(exported)
    caption="""# Adaptation components across context, bandwidth and batch size

**3D view.** Each of the 12 columns consists of three stacked cuboids. The x axis
compares three conditions for the same pretrained 12-layer GPT-2-small model:
initial context S=128 / GPU bandwidth 512 GB/s; S=512 / 512 GB/s; S=128 / 256 GB/s.
The y axis is batch size (1, 2, 4, 8), with categorical spacing. Each segment height
is its duration divided by the entire four-step PAISE batch decode time, times 100.
Labels give the sum of the three segments. The paired 2D panels use identical data,
colours and denominators; they provide unobstructed numerical reading.

Blue: standalone input layout and KV-index preparation. Red: fused output
reduction and layout. Gold: fused masked KV merge. Red and gold include useful
arithmetic; their full durations cannot be attributed to removable pure layout.
The stacks do not sum to 100% because other GPU/PIM computation, transfers and
synchronization are outside these three components.

Output length=4, seed=7, PIM KV reservation=1024, fixed AS+AV placement and original
precision/layout. GPU-PIM bandwidth remains 512 GB/s throughout. Reported GPU
bandwidth is the effective GPU memory service limit. One deterministic simulation
per condition/mode, without error bars or measured-device calibration.

Dagger: S=512 at batch 4 and 8 has GPU/PIM autoregressive token divergence. The
original GPU comparison remains failed; all PIM trajectories match independent
FP16 replay bitwise. The plot reports PAISE's own qualified timing, and does not
claim equivalent generated outputs at the marked points. PAISE minus GPU-only
and the historical Ideal are not exact pure-layout overhead counterfactuals.

This revision changes presentation only. No model runs, layout experiments,
precision changes, additional parameter conditions or interpolation were used.
"""
    (out/"caption.md").write_text(caption,encoding="utf-8")
    assert sha(source)==source_hash
    assert all(sha(inside(p))==digest for p,digest in historical.items())
    manifest={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file()}
    dump(out/"provenance.json",dict(generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        argv=sys.argv,cwd=str(ROOT),source_summary=str(source),source_summary_sha256=source_hash,
        source_script_sha256=sha(Path(__file__)),figure_contract_sha256=sha(ROOT/"configs/figures/m1_publication_contract_20261022.json"),source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        matplotlib=matplotlib.__version__,backend="Python/matplotlib",font="Liberation Sans",
        dimensions_mm={"3d":[183,112],"2d":[183,72]},dpi=600,preview=args.preview,
        plotted_rows=12,cuboids=36,simulations_executed=0,source_data_unchanged=True,
        preserved_figure_hashes=historical,qa=qa,files=manifest))
    print(json.dumps(dict(output=str(out),plot_rows=12,simulations=0,qa=qa),ensure_ascii=False))

if __name__=="__main__":main()
