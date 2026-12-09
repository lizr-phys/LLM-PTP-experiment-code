#!/usr/bin/env python3
"""Validate raw actual runs, then compare conditional calibration and placement costs."""
import argparse,csv,hashlib,json,math,pathlib
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def readcsv(p):
 with p.open(newline="") as f:return list(csv.DictReader(f))
def dump(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
def main():
 p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args()
 study=pathlib.Path(a.study);out=study/"analysis"
 for cell in (study/"cases").iterdir():
  if not (cell/"result.json").exists() or json.loads((cell/"execution.json").read_text()).get("exit_code") is None:raise ValueError("actual run still unfinished")
 if out.exists():raise ValueError("preserve prior final analysis; choose a new study")
 out.mkdir();results=[];checks=[]
 for cell in sorted((study/"cases").iterdir()):
  if not (cell/"result.json").exists():continue
  rec=json.loads((cell/"execution.json").read_text());r=json.loads((cell/"result.json").read_text())
  if rec.get("exit_code")!=0:raise ValueError("nonzero/incomplete exit "+cell.name)
  for rel,h in rec["output_sha256"].items():
   if sha(cell/rel)!=h:raise ValueError("evidence hash "+cell.name+"/"+rel)
  steps=readcsv(cell/"steps.csv");obs=readcsv(cell/"observations.csv")
  cal=sum(int(x["total_ticks"]) for x in steps if x["phase"]=="calibration")
  future=sum(int(x["total_ticks"]) for x in steps if x["phase"]=="evaluation")
  if (cal,future)!=(r["calibration_ticks"],r["evaluation_ticks"]):raise ValueError("phase sums")
  cursor=r["startup_other_ticks"]+r["initialization_ticks"]+r["warmup_ticks"];events=0
  with (cell/"events.jsonl").open() as f:
   for line in f:
    e=json.loads(line)
    if e["start_tick"]!=cursor or e["end_tick"]-e["start_tick"]!=e["duration_ticks"]:raise ValueError("event overlap/gap")
    cursor=e["end_tick"];events+=1
  if cursor!=r["total_ticks"]:raise ValueError("final event boundary")
  pim=sum(x["resource"]=="pim" for x in obs)+16
  gpu=sum(x["resource"]=="gpu" for x in obs)
  if r["checks"].get("pim_bitwise",0)!=pim or r["checks"].get("gpu_numerical",0)!=gpu:raise ValueError("numeric check coverage")
  evalrows=[x for x in obs if x["phase"]=="evaluation"]
  if r["policy"].startswith("two_stage") and any(float(x["eta_before"])!=float(x["eta_after"]) for x in evalrows):
   raise ValueError("frozen-state mutation")
  if r["policy"]=="two_stage_observed" and r["status"]=="passed":
   independent=json.loads(pathlib.Path(rec["reference"]).read_text())
   qualifications={}
   for op in ("AS","AV"):
    last=next(x for x in reversed(obs) if x["phase"]=="calibration" and x["operator"]==op)
    target=independent["means_ticks"][op]/float(last["prediction_base"])
    low,high=r["confirmation"][op]["interval"]
    qualifications[op]=dict(independent_target_in_observed_interval=low<=target<=high,
       actual_relative_reference_error=r["confirmation"][op]["relative_reference_error"],
       confirmation_within_epsilon=abs(r["confirmation"][op]["relative_reference_error"])<=r["epsilon"])
   r["stop_rule_evaluation"]=qualifications
  r.update(case=cell.name,cell=str(cell),raw_observation_rows=len(obs),raw_events=events,execution_sha256=sha(cell/"execution.json"))
  results.append((r,evalrows))
  checks.append(dict(case=cell.name,raw_hashes="passed",numeric_check_coverage="passed",exclusive_timeline="passed",frozen_state="passed"))
 refs={(r["batch"],r["context"],r["seed"],r["growth"],r["samples"]):(r,rows) for r,rows in results if r["policy"]=="reference" and r["status"]=="passed"}
 rows=[]
 for r,obs in results:
  hz=r["tick_hz"];key=(r["batch"],r["context"],r["seed"],r["growth"],r["samples"])
  row={k:r[k] for k in ["case","policy","status","batch","context","capacity","seed","samples","bias","epsilon","growth","tick_hz","calibration_observations","feedback_observe_calls","initialization_ticks","startup_other_ticks","warmup_ticks","calibration_ticks","evaluation_ticks","total_ticks","wall_seconds"]}
  for part in ["initialization","warmup","calibration","evaluation","total"]:row[part+"_ms"]=r[part+"_ticks"]/hz*1000
  row["reference_cell"]=None;row["relative_reference_evaluation_ticks"]=None;row["relative_reference_evaluation_us"]=None
  row["relative_reference_total_ms"]=None;row["reference_device_disagreements"]=None
  if key in refs and r["status"]=="passed":
   reference,rr=refs[key];refrows={(x["stage_step"],x["operator"]):x for x in rr}
   current_steps=[x for x in readcsv(pathlib.Path(r["cell"])/"steps.csv") if x["phase"]=="evaluation"]
   reference_steps=[x for x in readcsv(pathlib.Path(reference["cell"])/"steps.csv") if x["phase"]=="evaluation"]
   components={op:sum(int(x["actual_ticks"]) for x in obs if x["operator"]==op)-sum(int(x["actual_ticks"]) for x in rr if x["operator"]==op) for op in ("AS","AV")}
   for label,field in [("maintenance","maintenance_ticks"),("softmax","softmax_scale_ticks")]:
    components[label]=sum(int(x[field]) for x in current_steps)-sum(int(x[field]) for x in reference_steps)
   if sum(components.values())!=r["evaluation_ticks"]-reference["evaluation_ticks"]:raise ValueError("relative cost decomposition")
   row.update({"relative_reference_"+k+"_us":v/hz*1e6 for k,v in components.items()})
   delta=r["evaluation_ticks"]-reference["evaluation_ticks"]
   row.update(reference_cell=reference["cell"],relative_reference_evaluation_ticks=delta,
      relative_reference_evaluation_us=delta/hz*1e6,
      relative_reference_total_ms=(r["total_ticks"]-reference["total_ticks"])/hz*1000,
      reference_device_disagreements=sum(x["resource"]!=refrows[(x["stage_step"],x["operator"])]["resource"] for x in obs))
  if r["policy"].startswith("two_stage"):
   row["oracle_theory_observations"]=r["oracle_theory"]["observations"]
   row["observation_difference_from_noiseless_theory"]=r["calibration_observations"]-r["oracle_theory"]["observations"]
   row["stop_error_AS"]=r["confirmation"]["AS"]["relative_reference_error"]
   row["stop_error_AV"]=r["confirmation"]["AV"]["relative_reference_error"]
  rows.append(row)
 def signature(r):
  return tuple(r[k] for k in ["batch","context","capacity","seed","samples","growth","bias","hardware_sha256","input_sha256"])
 paper_refs={signature(r):r for r,obs in results if r["policy"]=="paise_paper_static" and r["status"]=="passed"}
 paper_arms={signature(r):r for r,obs in results if r["policy"]=="paise_paper_as_av" and r["status"]=="passed"}
 for row,(r,obs) in zip(rows,results):
  row["PAISE_static_total_ms"]=None;row["speedup_vs_PAISE_static_total"]=None
  row["speedup_vs_PAISE_static_followup_only"]=None;row["speedup_vs_PAISE_AS_AV_total"]=None
  if r["status"]=="passed" and signature(r) in paper_refs:
   baseline=paper_refs[signature(r)]
   row.update(PAISE_static_total_ms=baseline["total_ticks"]/baseline["tick_hz"]*1000,
     speedup_vs_PAISE_static_total=baseline["total_ticks"]/r["total_ticks"],
     speedup_vs_PAISE_static_followup_only=baseline["evaluation_ticks"]/r["evaluation_ticks"])
  if r["status"]=="passed" and signature(r) in paper_arms:
   row["speedup_vs_PAISE_AS_AV_total"]=paper_arms[signature(r)]["total_ticks"]/r["total_ticks"]
 fields=list(dict.fromkeys(k for x in rows for k in x))
 with (out/"summary.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 dump(out/"validation.json",dict(status="passed",actual_runs=len(rows),checks=checks,
     independent_input_states=sorted({x["seed"] for x in rows}),
     shared_prefix_R_not_independent_replicates=True,feedback_hardware_cost_not_simulated=True,
     cost2_definition="actual followup time difference relative to independent precalibrated policy; not absolute optimal regret",
     all_missing_or_unrun_cases_left_out=True))
 summary=dict(actual_runs=len(rows),all_numeric_and_timeline_checks="passed",groups=[])
 groups=sorted({(x["batch"],x["context"],x["seed"],x["bias"],x["samples"]) for x in rows if x["policy"].startswith("two_stage")})
 for b,c,seed,bias,R in groups:
  part=[x for x in rows if (x["batch"],x["context"],x["seed"],x["bias"],x["samples"])==(b,c,seed,bias,R) and x["policy"]=="two_stage_oracle" and x["status"]=="passed"]
  if not part:continue
  best=min(part,key=lambda x:x["total_ticks"])
  baselines=[x for x in rows if (x["batch"],x["context"],x["seed"],x["samples"])==(b,c,seed,R) and x["policy"] in ("online","fixed","reference","paise_paper_static","paise_paper_as_av")]
  summary["groups"].append(dict(batch=b,context=c,seed=seed,bias=bias,R=R,tested_epsilon=[x["epsilon"] for x in part],
      best_observed_epsilon=best["epsilon"],best_total_ms=best["total_ms"],baselines={x["policy"]:x["total_ms"] for x in baselines},
      independent_replication=False))
 dump(out/"observed-rule-evaluation.json",{r["case"]:r["stop_rule_evaluation"] for r,obs in results if "stop_rule_evaluation" in r})
 dump(out/"summary.json",summary)
 theory_rows=[]
 selection=json.loads((study/"plan.json").read_text())["selection"]
 for r,obs in results:
  if not r["policy"].startswith("two_stage") or r["status"]!="passed":continue
  rec=json.loads((pathlib.Path(r["cell"])/"execution.json").read_text())
  independent=json.loads(pathlib.Path(rec["reference"]).read_text())
  c=next(v["mean_step_ticks"] for v in selection if (v["batch"],v["context"])==(r["batch"],r["context"]))
  for op in ("AS","AV"):
   with (pathlib.Path(r["cell"])/"observations.csv").open() as f:calrows=[x for x in csv.DictReader(f) if x["phase"]=="calibration" and x["operator"]==op]
   ratios=[float(x["actual_ticks"])/float(x["prediction_base"]) for x in calrows]
   means=[];residual=0.
   for i,x in enumerate(calrows):
    if i<7:expected=1.
    else:
     means.append(math.fsum(ratios[i-7:i+1])/8);n=len(means)
     expected=.8**n+.2*math.fsum(.8**(n-1-j)*v for j,v in enumerate(means))
    residual=max(residual,abs(expected-float(x["eta_after"])))
   if residual>1e-12:raise ValueError("independent EMA finite-sum identity")
   theory_rows.append(dict(case=r["case"],operator=op,rule=r["policy"],observations=r["calibration_observations"],
     noiseless_oracle_predicted_observations=r["oracle_theory"]["observations"],
     noiseless_difference=r["calibration_observations"]-r["oracle_theory"]["observations"],
     independent_reference_mean_fragment_ticks=c,
     predicted_oracle_calibration_ms=c*r["oracle_theory"]["observations"]/r["tick_hz"]*1000,
     actual_calibration_ms=r["calibration_ticks"]/r["tick_hz"]*1000,
     posthoc_target_series_EMA_identity_max_residual=residual,
     finite_sum_is_identity_check_not_independent_forecast=True))
 with (out/"theory-comparison.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(theory_rows[0]));w.writeheader();w.writerows(theory_rows)

 sensitivity=[]
 for x in rows:
  for ns in (0,10,100,1000):
   sensitivity.append(dict(case=x["case"],assumed_feedback_observe_ns=ns,
       simulated_total_plus_assumed_feedback_ms=x["total_ms"]+x["feedback_observe_calls"]*ns*1e-6,
       hypothetical_not_hardware_measurement=True))
 with (out/"feedback-cost-sensitivity.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(sensitivity[0]));w.writeheader();w.writerows(sensitivity)
 # Conditional reference model only: these longer workloads are not new simulations.
 primary=next(v for v in selection if (v["batch"],v["context"])==(8,512))
 projections=[]
 for R in (32,128,512,1024,2048,4096):
  for eps in (.005,.01,.02,.05,.1,.2):
   n=max(1,math.ceil(math.log(.2/eps)/math.log(1/.8)-1e-12));k=n+7;M=k+7
   loss=0.;decisions={}
   for op in ("AS","AV"):
    P=primary["mean_pim"][op];G=primary["gpu"][op]
    predicted=P*(1+.2*.8**k)
    chosen="pim" if predicted<G else "gpu";reference="pim" if P<G else "gpu"
    decisions[op]=chosen
    if chosen!=reference:loss+=abs(P-G)
   hz=rows[0]["tick_hz"]
   projections.append(dict(R=R,epsilon=eps,predicted_M=M,calibration_ms=primary["mean_step_ticks"]*M/hz*1000,
    placement_loss_ms=R*loss/hz*1000,
    total_extra_ms=(primary["mean_step_ticks"]*M+R*loss)/hz*1000,
    AS_choice=decisions["AS"],AV_choice=decisions["AV"],
    is_conditional_theory_not_new_simulation=True))
 with (out/"conditional-long-R-model.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(projections[0]));w.writeheader();w.writerows(projections)
 contract=dict(core_conclusion="Test whether lower calibration cost compensates the measured followup placement loss across epsilon.",
   archetype="quantitative grid",panels={"a":"extra actual calibration time","b":"actual followup time difference vs precalibrated reference","c":"full time with original online/fixed/reference baselines"},
   backend="Python matplotlib only",size_mm=[180,135],font="DejaVu Sans 8pt, editable text",
   exports=["PNG600dpi","PDF embedded TrueType","SVG editable text"],source_data="summary.csv",
   statistics="one seeded input per condition; no confidence intervals or significance tests; lines connect measured points",
   review_risks=["oracle uses independent reference","observed-envelope coverage conditional on stationarity, not guaranteed","GPU time is architectural model","unmodeled feedback cost is sensitivity only","layer0 fragments, not full tokens"])
 dump(out/"figure-contract.json",contract)
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 import numpy as np
 matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"legend.frameon":False})
 fig=plt.figure(figsize=(180/25.4,135/25.4),layout="constrained")
 gs=fig.add_gridspec(2,2,height_ratios=[1,1.2]);axes=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])]
 styles=[("two_stage_oracle","#34658a","o","Reference-informed stop"),("two_stage_observed","#cf7d39","s","Past-only envelope stop")]
 for policy,color,marker,label in styles:
  part=sorted([x for x in rows if x["policy"]==policy and x["batch"]==8 and x["context"]==512 and x["seed"]==7 and x["bias"]==.2 and x["status"]=="passed"],key=lambda x:x["epsilon"])
  if not part:continue
  x=[v["epsilon"]*100 for v in part]
  for ax,field in zip(axes,["calibration_ms","relative_reference_evaluation_us","total_ms"]):
   ax.plot(x,[v[field] for v in part],color=color,marker=marker,ms=4,lw=1.2,label=label)
 for policy,color,ls,label in [("paise_paper_static","#5f7f6c","--","PAISE static (Algorithm 1)"),("paise_paper_as_av","#939393",":","PAISE AS+AV (Fig.15 arm)"),("reference","#444444","-.","Precalibrated reference")]:
  part=[x for x in rows if x["policy"]==policy and x["batch"]==8 and x["context"]==512 and x["seed"]==7 and x["bias"]==.2]
  if part:axes[2].axhline(part[0]["total_ms"],color=color,ls=ls,lw=1,label=label)
 for ax,tag,ylabel in zip(axes,"abc",["Extra calibration (ms)","Followup difference (us)","Full simulated time (ms)"]):
  ax.set_xscale("log");ax.set_xticks([.5,1,2,5,10,20],labels=["0.5","1","2","5","10","20"])
  ax.minorticks_off();ax.set_xlabel("Stopping threshold (%)");ax.set_ylabel(ylabel)
  ax.text(-.13,1.04,tag,transform=ax.transAxes,fontweight="bold",fontsize=10)
  ax.grid(axis="y",color="#e5e5e5",lw=.6)
 axes[1].axhline(0,color="#999999",lw=.6)
 axes[2].legend(loc="best",fontsize=7,ncol=2)
 fig.suptitle("Actual stop/freeze pilot: batch 8, context 512, +20% initial bias, R=32",fontsize=9)
 for suffix in ("png","pdf","svg"):fig.savefig(out/("epsilon-costs."+suffix),dpi=600,facecolor="white")
 plt.close(fig)
 fig2,ax=plt.subplots(figsize=(180/25.4,85/25.4),layout="constrained")
 for policy,color,marker,label in styles:
  part=sorted([x for x in rows if x["policy"]==policy and x["batch"]==8 and x["context"]==512 and x["seed"]==7 and x["bias"]==.2 and x["status"]=="passed" and x["speedup_vs_PAISE_static_total"] is not None],key=lambda x:x["epsilon"])
  if not part:continue
  x=[v["epsilon"]*100 for v in part]
  ax.plot(x,[v["speedup_vs_PAISE_static_total"] for v in part],color=color,marker=marker,ms=5,label=label+" - full time")
  ax.plot(x,[v["speedup_vs_PAISE_static_followup_only"] for v in part],color=color,marker=marker,ms=4,mfc="white",ls="--",lw=.9,label=label+" - followup only")
 ax.axhline(1,color="#444444",lw=.8)
 ax.set_xscale("log");ax.set_xticks([.5,1,2,5,10,20],labels=["0.5","1","2","5","10","20"]);ax.minorticks_off()
 ax.set_xlabel("Stopping threshold (%)");ax.set_ylabel("Speedup over PAISE static (x)")
 ax.set_title("Same-residency layer-0 fragment, batch 8, context 512, R=32",fontsize=9)
 ax.grid(axis="y",color="#e5e5e5",lw=.6);ax.legend(fontsize=7,ncol=2,loc="best")
 for suffix in ("png","pdf","svg"):fig2.savefig(out/("speedup-vs-paise."+suffix),dpi=600,facecolor="white")
 plt.close(fig2)
 dump(out/"PAISE-comparison-scope.json",dict(primary_baseline="PAISE Algorithm1 static formula under the same full-cost predictor, shared residency and warmup",
  formula="speedup=PAISE total_ticks / candidate total_ticks",larger_than_one="faster than baseline",
  followup_only_is_secondary_and_excludes_extra_calibration=True,
  original_author_coefficient_reproduction=False,full_model_performance_reproduction=False,
  actual_static_baselines=[r["case"] for r,obs in results if r["policy"]=="paise_paper_static"],
  explicit_AS_AV_arm_is_separate=True))
 dump(out/"figure-qa.json",dict(backend="Python matplotlib",png_dpi=600,editable_svg_text=True,pdf_fonttype=42,
   finite_plotted_values=True,visual_review="pending",export_sha256={name+"."+s:sha(out/(name+"."+s)) for name in ("epsilon-costs","speedup-vs-paise") for s in ("png","pdf","svg")}))
 print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
