#!/usr/bin/env python3
"""Independently audit online records and compare every measured endpoint with theory."""
import argparse,collections,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def write(p,rows):
 with Path(p).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):return list(csv.DictReader(Path(p).open()))
def span(errors,hold=8,eps=.01):
 run=0
 for i,v in enumerate(errors):
  run=run+1 if abs(v)<=eps+1e-14 else 0
  if run>=hold:return i-hold+1,i
 return None,None
def theory(l,b):
 error=abs(b)/100
 first=1 if error<=.01 else max(1,math.ceil(math.log(.01/error)/math.log(l)))
 return first+7
def audit(out,partial=False):
 plan=json.loads((out/"plan.json").read_text());before=json.loads((out/"provenance-before.json").read_text())
 contract=json.loads((out/"theory-contract.json").read_text())
 if sha(out/"theory-preregistered.csv")!=contract["csv_sha256"] or not contract["before_formal_sampling"]:raise ValueError("Prospective theory contract changed")
 registered={(int(r["batch"]),r["operator"],float(r["lambda_value"]),int(r["bias_percent"])):int(r["theoretical_noiseless_confirmed_update"]) for r in read(out/"theory-preregistered.csv")}
 if len(registered)!=312:raise ValueError("Missing prospective theory rows")
 resolution={}
 if (out/"validation-summary.json").exists():
  resolution=json.loads((out/"validation-summary.json").read_text())
  if resolution.get("status")!="passed" or not resolution["runtime_inputs_binary_unchanged"] or not resolution["primary_theory_and_epsilon_unchanged"]:raise ValueError("Unqualified reference-extension resolution")
  if sha(out/"study.json")!=resolution["original_study_sha256"] or sha(out/"provenance-after.json")!=resolution["original_provenance_after_sha256"]:raise ValueError("Original failure evidence changed")
  ext=out/"supplemental-b2-ref1280"
  if sha(ext/"study.json")!=resolution["extension_study_sha256"] or sha(ext/"provenance-after.json")!=resolution["extension_provenance_after_sha256"]:raise ValueError("Extension evidence changed")
  er=json.loads((ext/"provenance-after.json").read_text())
  if not er["runtime_unchanged"] or er["guard"]!=before["guard"] or sha(ROOT/"scripts/run_r2c2_bias_recovery.py")!=er["recovery_source_sha256"]:raise ValueError("Extension runtime changed")
  if resolution["reference_samples_by_batch"]!={"1":1024,"2":1280,"4":1024,"8":1024}:raise ValueError("Unexpected reference extension")
  if resolution["theory_preregistered_sha256"]!=contract["csv_sha256"]:raise ValueError("Primary theory changed")
 rows=[];allcal=[];trajectories={};audits=[];physical_checks=0;timing_hashes={};spot_processes=0;window_sensitivity=[]
 for n,h in before["guard"].items():
  if sha(ROOT/n)!=h:raise ValueError("Runtime guard mismatch "+n)
 batches=[]
 for b in plan["batches"]:
  paths=resolution.get("case_paths",{}).get(str(b),dict(calibration=f"calibration/b{b}",paired=f"paired/b{b}",spots={}))
  if any(not (out/rel).resolve().is_relative_to(out) for rel in [paths["calibration"],paths["paired"],*paths["spots"].values()]):raise ValueError("Case path escaped study")
  paired=out/paths["paired"]
  if not (paired/"result.json").exists():
   if partial:continue
   raise ValueError("Missing paired result")
  batches.append(b);cp=out/paths["calibration"];cr=json.loads((cp/"result.json").read_text())
  pr=json.loads((paired/"result.json").read_text())
  for folder,result in ((cp,cr),(paired,pr)):
   if result["status"]!="passed":raise ValueError("Unqualified result")
   rec=json.loads((folder/"execution.json").read_text())
   if rec.get("exit_code")!=0:raise ValueError("Missing successful execution receipt")
   for name in ("timing","feedback"):
    if sha(folder/(name+".csv"))!=result[name+"_sha256"] or result[name+"_sha256"]!=rec[name+"_sha256"]:raise ValueError("Evidence hash mismatch")
   physical_checks+=result["independent_bitwise_checks"]
   timing_hashes[str(folder.relative_to(out))]=result["timing_sha256"]
  raw=read(paired/"timing.csv");fb=read(paired/"feedback.csv");calraw=read(cp/"timing.csv")
  if len(raw)!=1040 or len(fb)!=512*39*2:raise ValueError("Unexpected sample count")
  for rec in raw+calraw:
   if rec["numerical_bitwise_passed"]!="True":raise ValueError("FP16 check failed")
  grouped=collections.defaultdict(list)
  for r in fb:grouped[(r["operator"],float(r["lambda_value"]),int(r["bias_percent"]))].append(r)
  for op in ("AS","AV"):
   samples=np.array([float(r["pim_service_ticks"]) for r in raw if r["operator"]==op and r["phase"]=="sample"])
   ref=np.array([float(r["pim_service_ticks"]) for r in calraw if r["operator"]==op and r["phase"]=="reference"])
   mu=float(np.mean(ref));quarters=np.array_split(ref,4)
   expected_reference=resolution.get("reference_samples_by_batch",{}).get(str(b),1024)
   if len(ref)!=expected_reference or len(ref)!=cr["samples"] or len(samples)!=512 or mu!=cr["reference_means_ticks"][op]:raise ValueError("Reference differs")
   if (max(np.mean(v) for v in quarters)-min(np.mean(v) for v in quarters))/mu>.002+1e-14:raise ValueError("Independent reference precision gate failed")
   allcal.append(dict(batch=b,operator=op,reference_samples=len(ref),reference_mean_ticks=mu,
       quarter_relative_spread=(max(np.mean(v) for v in quarters)-min(np.mean(v) for v in quarters))/mu,
       formal_mean_relative_shift=float(np.mean(samples)/mu-1),observed_shortest_exact_period_up_to64=next((period for period in range(1,65) if np.array_equal(samples[period:],samples[:-period])),None),raw_cv_percent=float(np.std(samples,ddof=1)/np.mean(samples)*100),
       window8_cv_percent=float(np.std(np.convolve(samples,np.ones(8)/8,"valid"),ddof=1)/mu*100)))
   noise=np.convolve(samples,np.ones(8)/8,"valid")/mu-1
   for lam in plan["lambdas"]:
    g=[];z=0.
    for xi in noise:z=lam*z+(1-lam)*float(xi);g.append(z)
    for bias in plan["bias_percent"]:
     chain=grouped[(op,lam,bias)];delta=bias/100;p=mu*(1+delta)
     measured=np.array([float(r["relative_error_signed"]) for r in chain[7:]])
     updates=np.arange(1,506)
     predicted=delta*lam**updates+np.array(g)
     residual=float(np.max(np.abs(measured-predicted)))
     zero=np.array([float(r["relative_error_signed"]) for r in grouped[(op,lam,0)][7:]])
     isolation_residual=float(np.max(np.abs(measured-zero-delta*lam**updates)))
     if isolation_residual>1e-11:raise ValueError("Initial-error isolation identity failed")
     if residual>1e-11:raise ValueError("Noise-aware theory does not reproduce online feedback")
     # Recompute eta directly from actual window ratios, independently of serialized feedback values.
     eta=1.;eta_max_resid=0.
     for i,r in enumerate(chain):
      if int(r["observation"])!=i+1 or int(r["update"])!=max(0,i-6):raise ValueError("Update index mismatch")
      if i>=7:eta=lam*eta+(1-lam)*float(np.mean(samples[i-7:i+1]))/p
      eta_max_resid=max(eta_max_resid,abs(eta-float(r["eta"])))
      if abs(float(r["predicted_ticks"])-p)>1e-8 or abs(float(r["pim_service_ticks"])-samples[i])>0:raise ValueError("Paired input differs")
     if eta_max_resid>1e-11:raise ValueError("Independent eta recomputation failed")
     start,hit=span(measured);theory_start,theory_hit=span(predicted)
     if (start,hit)!=(theory_start,theory_hit):raise ValueError("Theory and actual confirmation differ")
     ideals=theory(lam,bias)
     if ideals!=registered[(b,op,lam,bias)]:raise ValueError("Analytic count differs from prospective contract")
     actual=None if hit is None else hit+1
     summ=dict(batch=b,operator=op,lambda_value=lam,bias_percent=bias,initial_relative_error=abs(delta),
       prediction_ticks=p,reference_mean_ticks=mu,target_ratio=mu/p,eta_initial=1,
       epsilon_relative_time=.01,absolute_eta_tolerance_equivalent=.01*mu/p,
       theoretical_noiseless_confirmed_update=ideals,
       actual_confirmed_update=actual,actual_confirmed_observation=None if hit is None else hit+8,
       actual_minus_noiseless=None if actual is None else actual-ideals,
       disturbance_reconstruction_confirmed_update=None if theory_hit is None else theory_hit+1,
       censored=hit is None,eligible_update_budget=505,
       sustained_to_end=False if start is None else bool(np.all(np.abs(measured[start:])<=.01+1e-14)),
       later_out_of_bound_updates=0 if hit is None else int(np.sum(np.abs(measured[hit+1:])>.01+1e-14)),
       last128_pass_fraction=float(np.mean(np.abs(measured[-128:])<=.01+1e-14)),
       final_relative_error=float(abs(measured[-1])),
       tail_relative_error_rms=float(np.sqrt(np.mean(measured[-128:]**2))),
       theory_trajectory_max_abs_residual=residual,initial_error_isolation_max_abs_residual=isolation_residual,independent_eta_max_abs_residual=eta_max_resid,
       physical_timing_sha256=pr["timing_sha256"])
     old=[float(r["absolute_eta_error"]) for r in chain[7:]];_,oldhit=span(old)
     summ["old_absolute_eta_confirmed_update"]=None if oldhit is None else oldhit+1
     eta0_error=abs(1-mu/p)
     eta_theory=(1 if eta0_error<=.01 else max(1,math.ceil(math.log(.01/eta0_error)/math.log(lam))))+7
     summ["old_absolute_eta_noiseless_confirmed_update"]=eta_theory
     summ["old_absolute_eta_actual_minus_noiseless"]=None if oldhit is None else oldhit+1-eta_theory
     rows.append(summ);trajectories[(b,op,lam,bias)]=(updates,measured,predicted,np.array(g))
     for h in (8,16,32):
      hs,hh=span(measured,hold=h);_,ph=span(predicted,hold=h)
      if hh!=ph:raise ValueError("Confirmation-window theory reconstruction differs")
      actual_h=None if hh is None else hh+1;theory_h=ideals+h-8
      window_sensitivity.append(dict(batch=b,operator=op,lambda_value=lam,bias_percent=bias,hold=h,
       primary_preregistered_metric=h==8,epsilon_relative_time=.01,
       theoretical_noiseless_confirmed_update=theory_h,actual_confirmed_update=actual_h,
       actual_minus_noiseless=None if actual_h is None else actual_h-theory_h,
       disturbance_reconstruction_confirmed_update=None if ph is None else ph+1,
       censored=hh is None,
       sustained_to_end=False if hs is None else bool(np.all(np.abs(measured[hs:])<=.01+1e-14)),
       later_exited=False if hh is None else bool(np.any(np.abs(measured[hh+1:])>.01+1e-14)),
       observation_budget=512,eligible_update_budget=505,
       inference="H8 primary; H16/H32 exploratory same-data sensitivity, not independent experiments"))
     audits.append(dict(batch=b,operator=op,lambda_value=lam,bias_percent=bias,max_abs_residual=residual))
  # Independent process checks are a prefix comparison, not additional statistical replicates.
  for delta in (-80,80):
   sp=out/paths["spots"].get(str(delta),f"spot/b{b}-bias{delta:+d}")
   if not (sp/"result.json").exists():continue
   sr=json.loads((sp/"result.json").read_text());rec=json.loads((sp/"execution.json").read_text())
   if rec.get("exit_code")!=0 or sr["status"]!="passed":raise ValueError("Spot process failed")
   for n in ("timing","feedback"):
    if sha(sp/(n+".csv"))!=sr[n+"_sha256"] or sha(sp/(n+".csv"))!=rec[n+"_sha256"]:raise ValueError("Spot hash changed")
   single=read(sp/"feedback.csv")
   for op in ("AS","AV"):
    target=grouped[(op,.8,delta)][:64];check=[r for r in single if r["operator"]==op]
    if len(target)!=64 or len(check)!=64:raise ValueError("Spot row count")
    for x,y in zip(target,check):
     for name in ("pim_service_ticks","update","eta","relative_error_signed"):
      if x[name]!=y[name]:raise ValueError("Independent process disagrees with paired prefix")
   physical_checks+=sr["independent_bitwise_checks"];spot_processes+=1
   timing_hashes[str(sp.relative_to(out))]=sr["timing_sha256"]
 if not rows:raise ValueError("No complete batch yet")
 final=not partial
 if final:
  study=json.loads((out/"study.json").read_text())
  if resolution:
   if study["status"]!="incomplete" or len(study["failures"])!=1 or study["failures"][0]["batch"]!=2:raise ValueError("Unexpected original failure")
   if physical_checks!=resolution["independent_bitwise_checks"]:raise ValueError("Combined physical check count differs")
  elif study["status"]!="passed" or physical_checks!=study["independent_bitwise_checks"]:raise ValueError("Final collection incomplete")
  if len(batches)!=4:raise ValueError("Missing qualified batch")
  if len(rows)!=312 or spot_processes!=4:raise ValueError("Missing final endpoints or spots")
  after=json.loads((out/"provenance-after.json").read_text())
  if not after["runtime_inputs_binary_unchanged"] or after["guard"]!=before["guard"]:raise ValueError("Provenance failed")
 derived=out/("preview-main" if partial else "derived");derived.mkdir(exist_ok=True)
 write(derived/"theory-comparison.csv",rows);write(derived/"calibration-summary.csv",allcal);write(derived/"theory-trajectory-audit.csv",audits)
 # Every conditional adjacent comparison is retained, including nonmonotone noisy cases.
 comparisons=[]
 for b in batches:
  for op in ("AS","AV"):
   for lam in plan["lambdas"]:
    for sign in (-1,1):
     seq=sorted([r for r in rows if r["batch"]==b and r["operator"]==op and r["lambda_value"]==lam and r["bias_percent"]*sign>=0],key=lambda r:abs(r["bias_percent"]))
     for x,y in zip(seq,seq[1:]):
      a=x["actual_confirmed_update"];c=y["actual_confirmed_update"]
      comparisons.append(dict(batch=b,operator=op,lambda_value=lam,sign=sign,smaller_error=abs(x["bias_percent"]),
       larger_error=abs(y["bias_percent"]),smaller_actual=a,larger_actual=c,both_confirmed=a is not None and c is not None,
       nondecreasing=None if a is None or c is None else c>=a,strictly_slower=None if a is None or c is None else c>a))
 write(derived/"adjacent-error-comparisons.csv",comparisons)
 write(derived/"stability-window-sensitivity.csv",window_sensitivity)
 info=dict(status="partial" if partial else "complete",batches=batches,parameter_conditions=len(rows)//2,operator_endpoints=len(rows),
   first_confirmed=sum(not r["censored"] for r in rows),censored=sum(r["censored"] for r in rows),
   sustained_to_end=sum(r["sustained_to_end"] for r in rows),
   later_exited=sum(not r["censored"] and not r["sustained_to_end"] for r in rows),
   independent_bitwise_checks=physical_checks,
   max_theory_trajectory_residual=max(r["theory_trajectory_max_abs_residual"] for r in rows),
   max_initial_error_isolation_residual=max(r["initial_error_isolation_max_abs_residual"] for r in rows),
   adjacent_comparisons=len(comparisons),nonmonotone_adjacent_comparisons=sum(r["nondecreasing"] is False for r in comparisons),
   censored_adjacent_comparisons=sum(not r["both_confirmed"] for r in comparisons),
   fresh_physical_processes=len(timing_hashes),timing_sources_sha256=timing_hashes,
   attempted_physical_processes=resolution.get("attempted_physical_processes",len(timing_hashes)),
   attempted_independent_bitwise_checks=resolution.get("attempted_independent_bitwise_checks",physical_checks),
   calibration_extension_used=bool(resolution),
   confirmation_window_sensitivity={str(h):dict(endpoints=sum(r["hold"]==h for r in window_sensitivity),
       confirmed=sum(r["hold"]==h and not r["censored"] for r in window_sensitivity),
       censored=sum(r["hold"]==h and r["censored"] for r in window_sensitivity),
       sustained_to_end=sum(r["hold"]==h and r["sustained_to_end"] for r in window_sensitivity),
       later_exited=sum(r["hold"]==h and r["later_exited"] for r in window_sensitivity)) for h in (8,16,32)},
   integrity_review=dict(original_study_status="incomplete" if resolution else ("partial" if partial else "passed"),
       runtime_inputs_binary_unchanged=True,resolution_sha256=sha(out/"validation-summary.json") if resolution else None),
   statistical_replicates_per_batch=1,no_independent_replicate_CI=True,
   theory_status="Noiseless counts are prospective analytic values. Noise reconstruction uses observed disturbances and is an algebraic validation, not an independent prediction.",
   scope="Fixed GPT2-small layer0 context128 KV128 AS/AV, paired feedback only, no adaptive placement or full-system speedup",
   natural_static_predictor="Not available as an independent predictor in this probe; not fabricated",
   theory_contract_sha256=sha(out/"theory-contract.json"),theory_preregistered_sha256=contract["csv_sha256"],
   analysis_source_sha256=sha(Path(__file__)))
 plots(derived,rows,trajectories)
 report(derived,info,rows,allcal)
 dump(derived/"analysis.json",info)
 print(json.dumps(info,ensure_ascii=False))
 return info

def plots(out,rows,tr):
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
  "axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False})
 colors={.7:"#3C6E9F",.8:"#CF823E",.9:"#4D8A72"};magnitudes=[5,10,20,30,50,80];exports=[];layout=[]
 def save(fig,name):
  fig.set_dpi(300);fig.canvas.draw()
  from matplotlib.text import Text
  width,height=fig.canvas.get_width_height();renderer=fig.canvas.get_renderer();bad=[];hidden_ticks=set()
  for ax in fig.axes:
   for axis in (ax.xaxis,ax.yaxis):
    lo,hi=sorted(axis.get_view_interval())
    for tick in axis.get_major_ticks()+axis.get_minor_ticks():
     if not lo<=tick.get_loc()<=hi:hidden_ticks.update((id(tick.label1),id(tick.label2)))
  for t in fig.findobj(match=Text):
   if id(t) in hidden_ticks or not t.get_visible() or not t.get_text():continue
   box=t.get_window_extent(renderer)
   if box.x0 < -.5 or box.y0 < -.5 or box.x1 > width+.5 or box.y1 > height+.5:
    bad.append(t.get_text())
  layout.append(dict(figure=name,canvas_px=[width,height],outside_text=bad,nonrendered_tick_labels_excluded=len(hidden_ticks)))
  if bad:raise ValueError("Figure text outside canvas: "+str(bad))
  for ext in ("png","svg","pdf"):
   path=out/(name+"."+ext);fig.savefig(path,dpi=300,facecolor="white")
   exports.append(dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path)))
  plt.close(fig)
 def get(b,op,l,d):return next(r for r in rows if (r["batch"],r["operator"],r["lambda_value"],r["bias_percent"])==(b,op,l,d))
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.3),sharex=True,sharey=True,layout="constrained")
 for i,op in enumerate(("AS","AV")):
  for j,sgn in enumerate((-1,1)):
   ax=axes[i,j]
   for l,c in colors.items():
    rs=[get(1,op,l,sgn*d) for d in magnitudes]
    ys=[np.nan if r["censored"] else r["actual_confirmed_update"] for r in rs]
    ax.plot(magnitudes,[r["theoretical_noiseless_confirmed_update"] for r in rs],ls="--",color=c,lw=1)
    ax.plot(magnitudes,ys,color=c,marker="o",ms=3,ls="none",label=f"{l:.1f}")
   ax.set_title(f"{op} | prediction {'below' if sgn<0 else 'above'} reference",loc="left",fontsize=9)
   ax.set_xticks(magnitudes);ax.set_ylim(5,54);ax.grid(axis="y",alpha=.16)
   if i==1:ax.set_xlabel("Initial prediction error magnitude (%)")
   if j==0:ax.set_ylabel("Updates to 8-step confirmation")
 axes[0,0].legend(title="Lambda",ncol=3,fontsize=7,title_fontsize=7,loc="upper left")
 fig.suptitle("Initial error versus finite-window stabilization | batch 1",fontsize=11)
 fig.supxlabel("Dots: measured online feedback. Dashed: noiseless theory. Relative mean-time tolerance: 1%.",fontsize=7)
 save(fig,"initial-error-stability")
 # Robustness grid, separate operators and directions; no interpolation over NR.
 batches=sorted({r["batch"] for r in rows})
 fig,axes=plt.subplots(len(batches),4,figsize=(10.2,2.05*len(batches)+.7),squeeze=False,layout="constrained")
 for i,b in enumerate(batches):
  for j,(op,sgn) in enumerate((("AS",-1),("AS",1),("AV",-1),("AV",1))):
   ax=axes[i,j];local=[]
   for l,c in colors.items():
    rs=[get(b,op,l,sgn*d) for d in magnitudes];ys=[np.nan if r["censored"] else r["actual_confirmed_update"] for r in rs]
    local+=list(v for v in ys if math.isfinite(v))
    ax.plot(magnitudes,ys,marker="o",ms=2.5,lw=.8,color=c,label=f"{l:.1f}")
    ax.plot(magnitudes,[r["theoretical_noiseless_confirmed_update"] for r in rs],ls="--",lw=.7,color=c,alpha=.6)
   top=max([54]+local)*1.08
   for l,c in colors.items():
    missing=[d for d in magnitudes if get(b,op,l,sgn*d)["censored"]]
    ax.scatter(missing,[top]*len(missing),marker="^",s=17,color=c,clip_on=False)
   ax.set_ylim(4,top*1.1);ax.set_xticks([10,30,50,80]);ax.grid(axis="y",alpha=.12)
   ax.set_title(f"B{b}  {op}  {'under' if sgn<0 else 'over'}prediction",loc="left",fontsize=8)
   if j==0:ax.set_ylabel("Confirmation updates")
   if i==len(batches)-1:ax.set_xlabel("Initial error magnitude (%)")
 axes[0,0].legend(ncol=3,fontsize=6,loc="upper left")
 fig.suptitle("Measured confirmation versus noiseless theory across batch sizes",fontsize=11)
 fig.supxlabel("Dots: measured; dashed: theory; triangles: NR within 505 updates (symbolic height). One paired timing stream per batch.",fontsize=7)
 save(fig,"initial-error-batch-theory")
 # Signed trajectories test both signs and show the same theoretical damping law.
 fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained")
 for ax,op in zip(axes,("AS","AV")):
  for d,c in zip((5,20,80),("#4D8A72","#3C6E9F","#CF823E")):
   for sign in (-1,1):
    k,z,fit,g=tr[(1,op,.8,sign*d)];sel=k<=80
    ax.plot(k[sel],z[sel]*100,color=c,ls="-" if sign>0 else "--",lw=1,label=f"{sign*d:+d}%")
    # Independent theory values are exported in the source data audit; ideal reference at sparse updates.
    idx=np.arange(0,min(80,len(k)),8)
    ax.plot(k[idx],sign*d*.8**k[idx],marker="o",mfc="none",mec=c,ms=3,ls="none")
  ax.axhspan(-1,1,color="#BFC5CC",alpha=.3);ax.set_title(op,loc="left")
  ax.set_xlabel("EMA updates");ax.set_ylabel("Signed corrected time error (%)")
  ax.set_xlim(1,65);ax.set_xticks([1,10,20,30,40,50,60]);ax.set_ylim(-68,68);ax.set_yticks([-60,-40,-20,0,20,40,60]);ax.grid(axis="y",alpha=.12)
 axes[1].legend(ncol=2,fontsize=6,loc="upper right")
 fig.suptitle("Error trajectories | batch 1, lambda 0.8",fontsize=11)
 fig.supxlabel("Lines: actual online feedback. Hollow circles: noiseless theory. Shaded band: +/-1%.",fontsize=7)
 save(fig,"initial-error-trajectories")
 # A noisy example explains why first confirmation need not be monotone.
 if 2 in batches:
  fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained")
  for ax,op in zip(axes,("AS","AV")):
   for d,c in zip((0,20,80),("#777E87","#3C6E9F","#CF823E")):
    k,z,fit,g=tr[(2,op,.8,d)];s=k<=100
    ax.plot(k[s],z[s]*100,color=c,lw=.9,label=f"initial {d:+d}%")
    if d:
     ax.plot(k[s],d*.8**k[s],color=c,lw=.7,ls="--",alpha=.6)
   ax.axhspan(-1,1,color="#BFC5CC",alpha=.25)
   ax.set_title(op,loc="left");ax.set_xlabel("EMA updates");ax.set_ylabel("Signed corrected time error (%)")
   ax.set_xlim(1,90);ax.set_xticks([1,20,40,60,80]);ax.set_ylim(-5,20);ax.set_yticks([-5,0,5,10,15,20])
  axes[1].legend(fontsize=7);fig.suptitle("Batch 2: initial transient plus a common measured disturbance",fontsize=11)
  fig.supxlabel("Solid: measured. Dashed: noiseless. Vertical zoom: -5% to 20%; full data retained.",fontsize=7)
  save(fig,"initial-error-noise-decomposition")
 dump(out/"figure-exports.json",exports)
 dump(out/"layout-qa.json",layout)

def report(out,info,rows,cal):
 lines=["# Initial prediction error and observed convergence","",
  f"Completed {info['parameter_conditions']} paired settings with {info['operator_endpoints']} AS/AV endpoints. Simulator processes, {info['fresh_physical_processes']}.",
  f"Confirmed {info['first_confirmed']} endpoints, with {info['censored']} unconfirmed. From the start of the confirmation window, {info['sustained_to_end']} stayed within tolerance and {info['later_exited']} crossed the threshold again.","",
  "Each endpoint requires eight consecutive corrected mean times within 1% of the independent reference. The 512 observations yield 505 updates. See theory-comparison.csv for predicted and observed counts and their differences.",
  "Within a batch, all offsets and smoothing factors share the same measured history. Updates follow execution. The 156 combinations are dependent, so the analysis omits independent-sample confidence intervals.","",
  "## Batch 1, lambda = 0.8","",
  "| Initial bias magnitude | Predicted confirmation update | AS under/over | AV under/over |",
  "|---:|---:|---:|---:|"]
 for d in (5,10,20,30,50,80):
  find=lambda op,s:next(r["actual_confirmed_update"] for r in rows if (r["batch"],r["lambda_value"],r["operator"],r["bias_percent"])==(1,.8,op,s*d))
  lines.append(f"| {d}% | {theory(.8,d)} | {find('AS',-1)}/{find('AS',1)} | {find('AV',-1)}/{find('AV',1)} |")
 lines+=["","## Summary by batch size","",
  "| Batch | Endpoints | First confirmation | Sustained to end | Unconfirmed |",
  "|---:|---:|---:|---:|---:|"]
 for b in info["batches"]:
  rr=[r for r in rows if r["batch"]==b]
  lines.append(f"| {b} | {len(rr)} | {sum(not r['censored'] for r in rr)} | {sum(r['sustained_to_end'] for r in rr)} | {sum(r['censored'] for r in rr)} |")
 lines+=["","## Model checks","",
  "With a constant target, the signed timing error is delta * lambda^k. Round up to the first update within 1% and add seven confirmations.",
  "Under disturbances, the error is delta * lambda^k + g_k, where g_k = lambda*g_(k-1) + (1-lambda)*(window_mean/mean_ref-1).",
  f"The largest absolute step residual across all endpoints was {info['max_theory_trajectory_residual']:.3g}. This check uses measured disturbances to test the algebraic identity.",
  f"The number of reversals across comparable adjacent bias magnitudes was {info['nonmonotone_adjacent_comparisons']}. Adjacent comparisons affected by censoring numbered {info['censored_adjacent_comparisons']}.",
  "With negligible disturbance, confirmation counts increase in integer steps on a logarithmic scale with the initial error magnitude. Fluctuations can cancel errors or interrupt the confirmation window.","",
  "## Scope","",
  "The study uses layer 0 of GPT-2-small, AS and AV, context 128, KV capacity 128 and one initial state. Multi-state repeats, longer contexts and adaptive placement require separate measurements.",
  "The PAISE path uses nonzero PIM profiles. The probe has no independent static predictor for estimating natural initial error.",
  "The independent reference uses finite calibration runs. See calibration-summary.csv for sample counts, variation across calibration segments and drift in the evaluation mean.",
  "The original absolute eta threshold of 0.01 appears separately in theory-comparison.csv because the primary criterion measures relative timing error.",
  "The run retains the original simulator, hardware models, software versions and historical results."]
 lines+=["","## Confirmation window sensitivity on the same observations","",
  "The primary window is eight confirmations. Windows of 16 and 32 explore periodic threshold crossings in the same traces. The predicted count is K=N+H-1. See stability-window-sensitivity.csv.","",
  "| Consecutive confirmations H | Endpoints | First confirmation | Sustained | Later crossing | Unconfirmed |",
  "|---:|---:|---:|---:|---:|---:|"]
 for h,v in info["confirmation_window_sensitivity"].items():
  lines.append(f"| {h} | {v['endpoints']} | {v['confirmed']} | {v['sustained_to_end']} | {v['later_exited']} | {v['censored']} |")
 if info.get("calibration_extension_used"):
  lines[2:2]=["For batch 2, the initial 1024 reference samples failed the 0.2% segment consistency check. The failure and incomplete marker remain in the archive. A separate run used 1280 reference samples, followed by evaluation and independent checks. The 1% threshold, eight confirmations and predicted counts stayed fixed. See validation-summary.json for attempted and accepted processes.","",
   f"Simulator processes attempted, {info['attempted_physical_processes']}, of which {info['fresh_physical_processes']} passed. Bitwise checks across all attempts, {info['attempted_independent_bitwise_checks']}, of which the analysis uses {info['independent_bitwise_checks']}.",""]
 (out/"results.md").write_text("\n".join(lines)+"\n")
def main():
 p=argparse.ArgumentParser();p.add_argument("--study",required=True);p.add_argument("--partial",action="store_true");a=p.parse_args()
 audit(Path(a.study).resolve(),a.partial)
if __name__=="__main__":main()
