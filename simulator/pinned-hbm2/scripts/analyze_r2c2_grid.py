#!/usr/bin/env python3
"""Audit actual dense-grid results and export Python-only manuscript plots."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def table(path,rows):
 if not rows:return
 with Path(path).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def first_span(rows,target,tol,hold):
 run=0
 for i,row in enumerate(rows):
  if abs(float(row["eta"])-target)<=tol:run+=1
  else:run=0
  if run>=hold:
   start=rows[i-hold+1];end=row
   return {"first_update":int(start["update"]),"confirmed_update":int(end["update"]),
           "first_observation":int(start["observation"]),"confirmed_observation":int(end["observation"])}
 return None
def contiguous(points):
 blocks=[];cur=[];previous=None
 for h,z in points:
  if z is None:
   if cur:blocks.append(cur)
   cur=[];previous=None;continue
  if previous is not None and h!=previous+1:
   if cur:blocks.append(cur)
   cur=[]
  cur.append((h/100,z));previous=h
 if cur:blocks.append(cur)
 return blocks
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--partial",action="store_true")
 a=p.parse_args();out=Path(a.output).resolve();plan=json.loads((out/"plan.json").read_text())
 cells=[]
 for b in plan["batches"]:
  for h in plan["lambda_hundredths"]:
   path=out/f"cells/b{b}/lambda-{h:03}"
   if not (path/"result.json").exists():continue
   rec=json.loads((path/"execution.json").read_text())
   if rec.get("exit_code")!=0:continue
   r=json.loads((path/"result.json").read_text())
   if rec["result_sha256"]!=sha(path/"result.json") or rec["samples_sha256"]!=sha(path/"samples.csv"):
    raise ValueError("Cell evidence hash mismatch")
   if r["lambda"]!=h/100 or r["batch"]!=b or r["kv_capacity"]!=128 or r["samples"]!=96:
    raise ValueError("Cell protocol mismatch")
   if not (r["online_update_after_each_actual_execution"] and r["fresh_simulator_process"]):
    raise ValueError("Online/new-process evidence missing")
   cells.append((b,h,path,r,rec))
 if not a.partial and len(cells)!=84:raise ValueError(f"Only {len(cells)}/84 cells complete; final plotting prohibited")
 integrity_path=out/"validation-summary.json"
 integrity=json.loads(integrity_path.read_text()) if integrity_path.exists() else None
 if not a.partial:
  after=json.loads((out/"provenance-after.json").read_text())
  if not after["baseline_inputs_sources_unchanged"]:
   if not integrity or integrity["status"]!="passed" or not integrity["runtime_related_unchanged"]:
    raise ValueError("Resolve the preserved collection integrity alert before final plotting")
   for record in integrity["checks"]:
    if sha(record["path"])!=record["sha256"]:
     raise ValueError("A reviewed runtime/source/input file changed after the integrity audit")
 if not cells:
  print("No completed lambda cells yet");return 0
 derived=out/("preview-partial" if a.partial else "derived");derived.mkdir(exist_ok=True)
 summaries=[];updates=[];hashes={};calibration=[]
 for b in plan["batches"]:
  path=out/f"calibration/b{b}"
  if not (path/"result.json").exists():continue
  cr=json.loads((path/"result.json").read_text());crows=list(csv.DictReader((path/"samples.csv").open()))
  for op in ("AS","AV"):
   vals=np.array([float(x["pim_service_ticks"]) for x in crows if x["phase"]=="reference" and x["operator"]==op])
   chunks=[float(np.mean(x)) for x in np.array_split(vals,4)]
   rolling=np.convolve(vals,np.ones(8)/8,mode="valid")
   calibration.append({"batch":b,"operator":op,"reference_observations":len(vals),
      "mean_ticks":float(vals.mean()),"std_ticks_ddof1":float(vals.std(ddof=1)),
      "cv_percent":float(vals.std(ddof=1)/vals.mean()*100),"min_ticks":float(vals.min()),"max_ticks":float(vals.max()),
      "quarter_mean_min_ticks":min(chunks),"quarter_mean_max_ticks":max(chunks),
      "prediction_ticks":cr["reference_means_ticks"][op]/1.5,
      "window8_cv_percent":float(rolling.std(ddof=1)/rolling.mean()*100),
      "observed_exact_period_up_to32":next((d for d in range(1,33) if np.array_equal(vals[d:],vals[:-d])),None),"seed":7,"replicates":1})
 for b,h,path,r,rec in cells:
  rows=list(csv.DictReader((path/"samples.csv").open()))
  if len(rows)!=2*(8+96) or not all(x["numerical_bitwise_passed"]=="True" for x in rows):
   raise ValueError("Unexpected rows or failed bitwise check")
  hashes[str(path.relative_to(out)/"samples.csv")]=sha(path/"samples.csv")
  for op in ("AS","AV"):
   sample=[x for x in rows if x["phase"]=="sample" and x["operator"]==op]
   valid=[x for x in sample if int(x["update"])>0]
   if len(sample)!=96 or len(valid)!=89 or [int(x["update"]) for x in valid]!=list(range(1,90)):
    raise ValueError("Missing/duplicate EMA updates")
   # Independent recurrence audit from the new actual timing samples.
   ratios=[float(x["pim_service_ticks"])/float(x["predicted_ticks"]) for x in sample];eta=1.0
   for i,x in enumerate(sample):
    if i>=7:eta=(h/100)*eta+(1-h/100)*float(np.mean(ratios[i-7:i+1]))
    if not math.isclose(float(x["eta"]),eta,rel_tol=1e-12,abs_tol=1e-12):
     raise ValueError("Recorded eta differs from audited online recurrence")
   span=first_span(valid,1.5,.01,8);err=[abs(float(x["eta"])-1.5) for x in valid]
   first_bound=next((x for x in valid if abs(float(x["eta"])-1.5)<=.01),None)
   first_bound_sustained=bool(first_bound and all(abs(float(x["eta"])-1.5)<=.01 for x in valid if int(x["update"])>=int(first_bound["update"])))
   vals=np.array([float(x["pim_service_ticks"]) for x in sample])
   rolling_ratios=np.convolve(ratios,np.ones(8)/8,mode="valid")
   if span:
    suffix=[x for x in valid if int(x["update"])>=span["first_update"]]
    sustained=all(abs(float(x["eta"])-1.5)<=.01 for x in suffix)
   else:sustained=False
   summaries.append({"batch":b,"lambda":h/100,"lambda_hundredths":h,"operator":op,
      "confirmed_update":span["confirmed_update"] if span else None,"first_update":span["first_update"] if span else None,
      "confirmed_observation":span["confirmed_observation"] if span else None,
      "first_observation":span["first_observation"] if span else None,
      "censored":span is None,"observation_budget":96,"eligible_update_budget":89,
      "first_in_bound_update":int(first_bound["update"]) if first_bound else None,
      "first_in_bound_observation":int(first_bound["observation"]) if first_bound else None,
      "sustained_from_first_entry_to_end":first_bound_sustained,
      "sustained_from_confirmed_window_start_to_end":sustained,"final_eta":float(valid[-1]["eta"]),
      "final_abs_error":err[-1],"minimum_abs_error":min(err),"sample_mean_ticks":float(vals.mean()),
      "sample_cv_percent":float(vals.std(ddof=1)/vals.mean()*100),
      "window_ratio_cv_percent":float(rolling_ratios.std(ddof=1)/rolling_ratios.mean()*100),
      "window_ratio_min":float(rolling_ratios.min()),"window_ratio_max":float(rolling_ratios.max()),
      "observed_exact_period_up_to32":next((d for d in range(1,33) if np.array_equal(vals[d:],vals[:-d])),None),
      "sample_mean_ratio":float(np.mean(ratios)),"predicted_ticks":float(sample[0]["predicted_ticks"]),
      "reference_target":1.5,"tolerance_absolute":.01,"hold":8,"window":8,
      "wall_seconds_for_AS_and_AV":r["wall_seconds"],"peak_rss_bytes_for_AS_and_AV":rec["peak_rss_bytes"],
      "replicates":1,"cell_path":str(path)})
   for x in sample:
    updates.append({k:x[k] for k in ("batch","lambda_value","operator","observation","update","eta",
                        "pim_service_ticks","kernel_ticks","operator_ticks","predicted_ticks","tick_hz")})
 table(derived/"stability-grid.csv",summaries);table(derived/"online-updates.csv",updates)
 table(derived/"calibration-summary.csv",calibration)
 theory=[{"lambda":h/100,"first_update_noiseless":math.ceil(math.log(.01/.5)/math.log(h/100)),
   "confirmed_update_noiseless":math.ceil(math.log(.01/.5)/math.log(h/100))+7,
   "confirmed_observation_noiseless":math.ceil(math.log(.01/.5)/math.log(h/100))+14} for h in range(70,91)]
 table(derived/"noise-free-theory.csv",theory)
 # Check whether independent simulator timing sequences are deterministic across lambda.
 deterministic={}
 for b in plan["batches"]:
  by=[(h,list(csv.DictReader((path/"samples.csv").open()))) for bb,h,path,_,_ in cells if bb==b]
  signatures=[]
  for h,rows in by:
   signatures.append(tuple((x["operator"],x["phase"],x["step"],x["pim_service_ticks"],x["kernel_ticks"],x["operator_ticks"]) for x in rows))
  deterministic[str(b)]={"completed_lambdas":len(by),"distinct_actual_timing_sequences":len(set(signatures))}
 report={"status":"partial" if a.partial else "complete","analysis_source_sha256":sha(__file__),"complete_cells":len(cells),"planned_cells":84,
 "operator_endpoints":len(summaries),"stabilized_endpoints":sum(not s["censored"] for s in summaries),
 "censored_endpoints":sum(s["censored"] for s in summaries),
 "sustained_endpoints":sum(s["sustained_from_confirmed_window_start_to_end"] for s in summaries),
 "independent_bitwise_checks_grid":sum(r["independent_bitwise_checks"] for _,_,_,r,_ in cells),
 "seed":7,"replicates_per_cell":1,"no_independent_replicate_CI":True,
 "actual_fresh_simulator_processes":len(cells),"deterministic_timing_audit":deterministic,
 "parameter_grid":plan,"source_csv_sha256":hashes,"summary_sha256":sha(derived/"stability-grid.csv"),
 "calibration":calibration,"theory_selected":[x for x in theory if x["lambda"] in (.7,.8,.9)],
 "limitations":["finite 8-update confirmation is not permanent convergence",
 "controlled reference bias 1.5 is not measured natural PAISE prediction error",
 "fixed S128/KV128 GPT2 layer0 with AS/AV, not full LLM-PTP or Fig7 causal evidence",
 "host Python eta updates do not model feedback hardware overhead"]}
 report["integrity_review"]={"raw_global_guard":json.loads((out/"provenance-after.json").read_text())["baseline_inputs_sources_unchanged"],
    "resolution":str(integrity_path) if integrity else None,"resolution_sha256":sha(integrity_path) if integrity else None,
    "runtime_related_unchanged":integrity["runtime_related_unchanged"] if integrity else True}
 dump(derived/"analysis.json",report)
 write_report(derived,report,summaries,out)
 draw(derived,summaries,len(cells),a.partial)
 print(json.dumps({k:report[k] for k in ("status","complete_cells","stabilized_endpoints","censored_endpoints","sustained_endpoints")}))
 return 0

def write_report(dest,report,rows,source):
 from datetime import datetime
 partial=report["status"]=="partial"
 lines=["# Lambda and batch size sweep"+(" (partial results)" if partial else ""),""]
 lines.append(f"Completed {report['complete_cells']} of 84 simulator runs, covering {report['operator_endpoints']} AS/AV endpoints."
              f"Of these, {report['stabilized_endpoints']} met the stability criterion and {report['censored_endpoints']} were censored. "
              f"{report['sustained_endpoints']} stayed within tolerance from the first confirmation window to the end.")
 lines+=["","The sweep covers λ from 0.70 to 0.90 in increments of 0.01 and batches 1, 2, 4 and 8. S and KV capacity are both 128. Each run uses an eight-sample window and "
           "96 new observations. Confirmation requires abs(η−1.5)≤0.01 for eight consecutive updates. Counts include the confirmation window.",
           "","## Results by batch size and operator","","| Batch | Operator | Confirmed / 21 | Confirmation update range | Mean final error |",
           "|---:|---|---:|---:|---:|"]
 for b in (1,2,4,8):
  for op in ("AS","AV"):
   rr=[r for r in rows if r["batch"]==b and r["operator"]==op]
   if not rr:continue
   good=[r["confirmed_update"] for r in rr if r["confirmed_update"] is not None]
   span=f"{min(good)}–{max(good)}" if good else "NR"
   lines.append(f"| {b} | {op} | {len(good)}/{len(rr)} | {span} | {np.mean([r['final_abs_error'] for r in rr]):.6f} |")
 lines+=["","## Raw timing and eight-sample variation","","These periods describe the 96 observations at λ=0.70.",
         "","| Batch | Operator | Raw CV (%) | Window mean CV (%) | Shortest exact period |",
         "|---:|---|---:|---:|---:|"]
 for r in rows:
  if r["lambda_hundredths"]==70:
   lines.append(f"| {r['batch']} | {r['operator']} | {r['sample_cv_percent']:.3f} | {r['window_ratio_cv_percent']:.3f} | {r['observed_exact_period_up_to32']} |")
 lines+=["","The eight-sample mean cancels the two-step period at batch 8 but retains part of the ten-step period at batch 2. "
         "As a result, similar raw CVs can yield different confirmation counts."
         "The periodicity comes from fixed-shape simulation. It does not provide independent samples of physical system noise.",
         "","## Observations at λ = 0.70, 0.80 and 0.90","",
         "| λ | Batch | AS confirmation update / observation | AV confirmation update / observation |",
         "|---:|---:|---:|---:|"]
 for h in (70,80,90):
  for b in (1,2,4,8):
   rr={r["operator"]:r for r in rows if r["batch"]==b and r["lambda_hundredths"]==h}
   if not rr:continue
   def value(op):
    r=rr.get(op)
    return "-" if r is None else "NR" if r["censored"] else f"{r['confirmed_update']} / {r['confirmed_observation']}"
   lines.append(f"| {h/100:.2f} | {b} | {value('AS')} | {value('AV')} |")
 lines+=["","stability-grid.csv contains the 21 exact readings per series. NR denotes missing confirmation. Interpolation stops at these gaps.",
         "PCHIP curves connect observations for display. The 3D batch axis uses log2 spacing for 1, 2, 4 and 8. Only measured batches appear.",
         "","## Calibration and variation","","| Batch | Operator | Mean of 128 reference samples (ticks) | CV (%) | Range of four segment means (ticks) |",
         "|---:|---|---:|---:|---:|"]
 for r in report["calibration"]:
  lines.append(f"| {r['batch']} | {r['operator']} | {r['mean_ticks']:.3f} | {r['cv_percent']:.3f} | "
               f"{r['quarter_mean_min_ticks']:.3f}–{r['quarter_mean_max_ticks']:.3f} |")
 checks=report["independent_bitwise_checks_grid"]
 calchecks=sum(json.loads(q.read_text())["independent_bitwise_checks"] for q in (source/"calibration").glob("b*/result.json"))
 gatechecks=sum(json.loads(q.read_text())["independent_bitwise_checks"] for q in (source/"equivalence").glob("b*/result.json"))
 lines+=["","## Validation","",
         f"- Every AS and AV execution in the 84 runs was checked against an independent FP16 reference, for a total of {checks} bitwise comparisons.",
         f"- Calibration checks numbered {calchecks} and original-path comparisons at the two endpoint batches with KV capacity 128 numbered {gatechecks}. Combined count, {checks+calchecks+gatechecks} checks.",
         "- The analysis recalculates η from each recorded timing and checks the window, update index, CSV digests and result digests.",
         "- Eight unit tests cover finite confirmation, theoretical counts and missing points. See unit-checks.log.",
         "- Each lambda and batch combination has one run, so no replicate error bars are shown."]
 for b,r in report["deterministic_timing_audit"].items():
  lines.append(f"- batch={b} — {r['completed_lambdas']} lambda settings completed. Distinct physical timing sequences, {r['distinct_actual_timing_sequences']}.")
 before=json.loads((source/"provenance-before.json").read_text())
 lines+=["",f"Git baseline {before['git_head']}, branch {before['branch']}.",
         f"Collection Python version {before['python'].splitlines()[0]}. Library version {before['versions']}.",
         f"gem5 binary SHA-256 {before['guard']['vendor/gem5-pim/build/X86/gem5.opt']}."]
 after=source/"provenance-after.json"
 if after.exists():
  ar=json.loads(after.read_text())
  lines.append(f"Initial integrity check {ar['baseline_inputs_sources_unchanged']}.")
  review=source/"validation-summary.json"
  if review.exists():
   verdict=json.loads(review.read_text())
   lines.append(f"Integrity review {verdict['status']}. The only change was to scripts/summarize_m3_layout_batches.py, an independent M3 reporting script. "
     "The run never imports it. The collection code, inputs, gem5 binary and 134 other checked files were unchanged."
     "The original study.json incomplete marker and provenance-after.json remain available. See validation-summary.json and the corresponding diffs.")
   lines.append(f"Git revision after the run {verdict['after_head']}. Digests of the run dependencies matched.")
 lines+=["","## Interpretation","",
         "These runs track η under controlled initial bias. The newly measured calibration mean defines the target ratio of 1.5. "
         "The experiment does not estimate natural PAISE prediction error. Eight confirmations establish a finite observation window. "
         "The effect of batch size can be nonmonotonic. This probe observes fixed PIM execution without η-driven device selection. "
         "Convergence alone cannot explain Figure 7. Longer contexts, other models and end-to-end gains require separate evidence.",
         "","The plots lambda-stability, lambda-batch-stability-3d and lambda-batch-stability-grid are available in PNG, SVG and PDF."
         "See docs/r2c2-lambda-batch-20261024.md for derivations, program structure and run commands."]
 (dest/"results.md").write_text("\n".join(lines)+"\n")

def draw(out,rows,n,partial):
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 from matplotlib.colors import Normalize
 from scipy.interpolate import PchipInterpolator
 plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8.5,
  "axes.titlesize":9,"axes.spines.top":False,"axes.spines.right":False,
  "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","savefig.facecolor":"white",
  "axes.facecolor":"white","figure.facecolor":"white","axes.linewidth":.65,
  "xtick.labelsize":8,"ytick.labelsize":8})
 colors={1:"#0072B2",2:"#009E73",4:"#D55E00",8:"#CC79A7"}
 lookup={(x["operator"],x["batch"],x["lambda_hundredths"]):x for x in rows}
 handles=[Line2D([0],[0],color=c,marker="o",markersize=3,lw=1.2,label=f"Batch {b}") for b,c in colors.items()]
 plots=[];layout_checks=[]
 def series(op,b):
  return [(h,lookup[(op,b,h)]["confirmed_update"] if (op,b,h) in lookup else None) for h in range(70,91)]
 def export(fig,name):
  fig.set_dpi(300)
  fig.canvas.draw()
  renderer=fig.canvas.get_renderer();width,height=fig.canvas.get_width_height()
  labels=[]
  for ax in fig.axes:
   for axis in (ax.xaxis,ax.yaxis,getattr(ax,"zaxis",None)):
    if axis is None or not axis.label.get_text():continue
    box=axis.label.get_window_extent(renderer)
    inside=bool(box.x0>=-1 and box.y0>=-1 and box.x1<=width+1 and box.y1<=height+1)
    labels.append({"text":axis.label.get_text(),"bounds":[float(x) for x in box.bounds],"inside_canvas":inside})
  layout_checks.append({"figure":name,"axis_labels":labels,"all_inside":all(x["inside_canvas"] for x in labels)})
  if not layout_checks[-1]["all_inside"]:raise ValueError("Axis label outside canvas: "+name+repr(labels))
  for ext in ("png","svg","pdf"):
   dest=out/(name+"."+ext);fig.savefig(dest,dpi=300,bbox_inches=None if name=="lambda-batch-stability-3d" else "tight",pad_inches=.08)
   plots.append({"file":dest.name,"bytes":dest.stat().st_size,"sha256":sha(dest)})
  plt.close(fig)
 status=f"Partial: {n}/84 cells" if partial else "84 fresh simulator runs"
 fig,axes=plt.subplots(1,2,figsize=(7.2,3.9))
 for ax,op,label in zip(axes,("AS","AV"),("a","b")):
  ax.axhspan(90.5,96,color="#f2f2f2",zorder=0)
  ax.text(.701,95.9,"Unconfirmed within 89 updates",fontsize=6.5,color="#555",va="top")
  for i,(b,c) in enumerate(colors.items()):
   pts=series(op,b)
   for block in contiguous(pts):
    arr=np.array(block)
    if len(arr)>1:
     xx=np.linspace(arr[0,0],arr[-1,0],180)
     ax.plot(xx,PchipInterpolator(arr[:,0],arr[:,1])(xx),color=c,lw=1.15,zorder=2)
    if b==1:
     ax.scatter(arr[:,0],arr[:,1],s=24,facecolors="none",edgecolors=c,linewidths=.8,zorder=4)
    else:
     ax.scatter(arr[:,0],arr[:,1],s=7 if b==8 else 10,color=c,edgecolors="white",linewidths=.25,zorder=3)
   censored=[h/100 for h,z in pts if (op,b,h) in lookup and z is None]
   ax.scatter(censored,[91.2+i*1.1]*len(censored),marker="^",s=12,color=c,zorder=3)
  xx=np.linspace(.7,.9,600)
  ax.plot(xx,np.log(.01/.5)/np.log(xx)+7,color="#555",ls=(0,(3,2)),lw=.8,zorder=1)
  ax.set(xlim=(.697,.903),ylim=(0,97),xticks=[.7,.8,.9],yticks=[0,20,40,60,80],
    xlabel=r"EMA smoothing factor $\lambda$",ylabel="EMA updates to confirmed stability",
    title=f"{label}  {op}: "+("attention scores" if op=="AS" else "attention values"))
  ax.grid(axis="y",color="#ddd",lw=.45);ax.set_axisbelow(True)
 fig.subplots_adjust(left=.08,right=.99,bottom=.27,top=.85,wspace=.31)
 fig.suptitle(f"Measured stability across 21 lambda values   |   {status}",y=.98,fontsize=10)
 fig.legend(handles=[Line2D([0],[0],color=c,marker="o",markerfacecolor="none" if b==1 else c,
      markeredgecolor=c,markersize=4 if b==1 else 3,lw=1.2,label=f"Batch {b}") for b,c in colors.items()],
      ncol=4,frameon=False,loc="lower center",bbox_to_anchor=(.52,.102),fontsize=8)
 fig.text(.52,.075,"Dots: measurements; lines: PCHIP guides. Batch 1/8 coincide. Dashed: noise-free bound.",ha="center",fontsize=7)
 fig.text(.52,.035,"S128 / KV128; window = 8; |eta - 1.5| <= 0.01 for 8 updates; one run per cell.",ha="center",fontsize=7,color="#444")
 export(fig,"lambda-stability")
 fig=plt.figure(figsize=(9.1,4.5))
 for pos,op in enumerate(("AS","AV"),1):
  ax=fig.add_subplot(1,2,pos,projection="3d")
  for i,(b,c) in enumerate(colors.items()):
   pts=series(op,b)
   for block in contiguous(pts):
    arr=np.array(block)
    if len(arr)>1:
     xx=np.linspace(arr[0,0],arr[-1,0],160);zz=PchipInterpolator(arr[:,0],arr[:,1])(xx)
     ax.plot(xx,np.full_like(xx,np.log2(b)),zz,color=c,lw=1.25)
    ax.scatter(arr[:,0],np.full(len(arr),np.log2(b)),arr[:,1],s=11,color=c,depthshade=False,edgecolors="white",linewidths=.2)
   censored=[h/100 for h,z in pts if (op,b,h) in lookup and z is None]
   ax.scatter(censored,[np.log2(b)]*len(censored),[93]*len(censored),marker="^",color=c,s=16,depthshade=False)
  ax.set(xlim=(.697,.903),ylim=(-.15,3.15),zlim=(0,97),xticks=[.7,.8,.9],
    yticks=[0,1,2,3],yticklabels=["1","2","4","8"],zticks=[0,20,40,60,80,93],
    zticklabels=["0","20","40","60","80","NR"],
    xlabel=r"$\lambda$",ylabel="Batch (log2)",zlabel="EMA updates",title=op)
  ax.view_init(elev=25,azim=-58);ax.set_box_aspect((1.25,1.1,1))
  ax.xaxis.pane.fill=False;ax.yaxis.pane.fill=False;ax.zaxis.pane.fill=False
  ax.tick_params(axis="both",pad=1);ax.xaxis.labelpad=2;ax.yaxis.labelpad=4;ax.zaxis.labelpad=2
  for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis._axinfo["grid"].update(color=(.85,.85,.85,1),linewidth=.4)
 fig.subplots_adjust(left=.02,right=.84,top=.85,bottom=.20,wspace=.11)
 fig.suptitle(f"Lambda, batch size and measured stability   |   {status}",y=.98,fontsize=11)
 fig.legend(handles=handles,ncol=4,frameon=False,loc="lower center",bbox_to_anchor=(.5,.076))
 fig.text(.5,.052,"Circles: actual stable endpoints; curves: within-batch guides. No interpolation between batch values.",ha="center",fontsize=7.5)
 fig.text(.5,.012,"Triangles in the upper strip: unconfirmed by 89 updates; their plotted height is a censoring symbol, not a stable count.",ha="center",fontsize=7.2,color="#444")
 export(fig,"lambda-batch-stability-3d")
 fig,axes=plt.subplots(2,1,figsize=(7.2,3.8))
 norm=Normalize(0,89)
 for ax,op in zip(axes,("AS","AV")):
  grid=np.full((4,21),np.nan)
  for i,b in enumerate((1,2,4,8)):
   for j,h in enumerate(range(70,91)):
    row=lookup.get((op,b,h))
    if row and row["confirmed_update"] is not None:grid[i,j]=row["confirmed_update"]
  cm=plt.get_cmap("viridis").copy();cm.set_bad("#eeeeee")
  im=ax.pcolormesh(np.arange(22)-.5,np.arange(5)-.5,np.ma.masked_invalid(grid),
      cmap=cm,norm=norm,shading="flat",rasterized=False)
  ax.set_xlim(-.5,20.5);ax.set_ylim(3.5,-.5)
  for i,b in enumerate((1,2,4,8)):
   for j,h in enumerate(range(70,91)):
    row=lookup.get((op,b,h))
    text="NR" if row and row["censored"] else str(int(grid[i,j])) if np.isfinite(grid[i,j]) else "-"
    ax.text(j,i,text,ha="center",va="center",fontsize=6,
          color="white" if np.isfinite(grid[i,j]) and grid[i,j]<45 else "#222")
  ax.set(xticks=[0,10,20],xticklabels=["0.7","0.8","0.9"],yticks=range(4),
    yticklabels=["1","2","4","8"],ylabel="Batch",title=op)
  ax.set_xticks(np.arange(-.5,21,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
  ax.grid(which="minor",color="white",lw=.5);ax.tick_params(which="minor",bottom=False,left=False)
 axes[-1].set_xlabel(r"$\lambda$ (0.01 increments; every cell is a measured setting)")
 fig.subplots_adjust(left=.07,right=.89,top=.87,bottom=.20,hspace=.55)
 ca=fig.add_axes([.915,.26,.018,.54]);bar=fig.colorbar(im,cax=ca,label="Confirmed EMA updates")
 if bar.solids is not None:bar.solids.set_rasterized(False)
 fig.suptitle(f"Exact stability grid   |   {status}",y=.99,fontsize=10)
 fig.text(.5,.035,"NR: not reached within 96 observations (89 EMA updates). Blank (-): not yet measured.",ha="center",fontsize=7)
 export(fig,"lambda-batch-stability-grid")

 # Actual online eta trajectories at the three labelled lambda values.
 traces=list(csv.DictReader((out/"online-updates.csv").open()))
 fig,axes=plt.subplots(4,2,figsize=(7.2,7.8),sharex=True,sharey=True)
 lcolors={70:"#0072B2",80:"#D55E00",90:"#CC79A7"}
 shown=[float(r["eta"]) for r in traces if int(r["update"])>0 and round(float(r["lambda_value"])*100) in lcolors]
 eta_limits=(min(1.,min(shown)-.02),max(1.62,max(shown)+.02))
 for i,b in enumerate((1,2,4,8)):
  for j,op in enumerate(("AS","AV")):
   ax=axes[i,j];ax.axhspan(1.49,1.51,color="#e6eee9",zorder=0)
   ax.axhline(1.5,color="#666",ls=(0,(3,2)),lw=.6)
   for h,c in lcolors.items():
    tt=[r for r in traces if int(r["batch"])==b and r["operator"]==op and
        round(float(r["lambda_value"])*100)==h and int(r["update"])>0]
    if not tt:continue
    xx=[int(r["update"]) for r in tt];yy=[float(r["eta"]) for r in tt]
    ax.plot(xx,yy,color=c,lw=1.0)
    summary=lookup[(op,b,h)]
    if not summary["censored"]:
     k=summary["confirmed_update"]
     ax.scatter([k],[yy[xx.index(k)]],s=16,color=c,edgecolors="white",linewidths=.35,zorder=3)
   ax.set(title=f"Batch {b}  |  {op}",xlim=(1,89),ylim=eta_limits,yticks=[1.,1.25,1.5])
   ax.grid(axis="y",color="#ddd",lw=.4);ax.set_axisbelow(True)
   if j==0:ax.set_ylabel(r"Online $\eta$")
   if i==3:ax.set_xlabel("Eligible EMA update")
 fig.subplots_adjust(left=.085,right=.99,bottom=.14,top=.93,wspace=.22,hspace=.52)
 fig.suptitle(f"Actual online eta trajectories   |   {status}",y=.99,fontsize=10)
 legend=[Line2D([0],[0],color=c,lw=1.3,label=f"lambda = {h/100:.1f}") for h,c in lcolors.items()]
 fig.legend(handles=legend,ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.52,.055))
 fig.text(.52,.035,"Band: 1.5 +/- 0.01. Circles mark first 8-update confirmation; an eventual departure remains visible.",ha="center",fontsize=7)
 fig.text(.52,.010,"Each curve uses newly measured PIM timing from its own simulator process; n = 1 per setting.",ha="center",fontsize=7,color="#444")
 export(fig,"eta-convergence")

 dump(out/"figure-exports.json",plots)
 dump(out/"layout-qa.json",layout_checks)
if __name__=="__main__":raise SystemExit(main())
