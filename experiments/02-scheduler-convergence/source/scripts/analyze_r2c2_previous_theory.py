#!/usr/bin/env python3
"""Add complete analytic comparisons for the earlier absolute-eta-tolerance grid."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open()))
def hit(values):
 run=0
 for i,v in enumerate(values):
  run=run+1 if abs(v)<=.01+1e-14 else 0
  if run>=8:return i+1
 return None
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 old=ROOT/"results/r2c2-lambda-batch-20261024";an=json.loads((old/"derived/analysis.json").read_text())
 vr=json.loads((old/"validation-summary.json").read_text())
 if an["status"]!="complete" or vr["status"]!="passed":raise ValueError("Earlier evidence unqualified")
 grid=read(old/"derived/stability-grid.csv");rows=[]
 for b in (1,2,4,8):
  for h in range(70,91):
   l=h/100;rel=f"cells/b{b}/lambda-{h:03d}/samples.csv";path=old/rel
   if sha(path)!=an["source_csv_sha256"][rel]:raise ValueError("Earlier raw source hash changed")
   data=read(path)
   for op in ("AS","AV"):
    rr=[r for r in data if r["operator"]==op and r["phase"]=="sample"]
    if len(rr)!=96:raise ValueError("Earlier row count")
    target=1.5;actual=np.array([float(r["eta"])-target for r in rr[7:]])
    ratio=np.array([float(r["pim_service_ticks"])/float(r["predicted_ticks"]) for r in rr])
    xi=np.convolve(ratio,np.ones(8)/8,"valid")-target
    g=0.;pred=[]
    for k,v in enumerate(xi,1):g=l*g+(1-l)*float(v);pred.append(-.5*l**k+g)
    residual=float(np.max(np.abs(actual-np.array(pred))))
    if residual>1e-11:raise ValueError("Earlier theory reconstruction differs")
    actual_hit=hit(actual);pred_hit=hit(pred)
    oldrow=next(r for r in grid if int(r["batch"])==b and r["operator"]==op and int(r["lambda_hundredths"])==h)
    old_hit=None if not oldrow["confirmed_update"] else int(oldrow["confirmed_update"])
    if actual_hit!=old_hit or pred_hit!=actual_hit:raise ValueError("Earlier stable count differs")
    theory=math.ceil(math.log(.01/.5)/math.log(l))+7
    rows.append(dict(batch=b,operator=op,lambda_value=l,target_ratio=target,eta_initial=1,
      tolerance_type="absolute_eta",tolerance=.01,observations=96,eligible_updates=89,
      theoretical_noiseless_confirmed_update=theory,actual_confirmed_update=actual_hit,
      actual_minus_noiseless=None if actual_hit is None else actual_hit-theory,
      disturbance_reconstruction_confirmed_update=pred_hit,censored=actual_hit is None,
      theory_trajectory_max_abs_residual=residual,raw_samples_sha256=sha(path)))
 with (out/"previous-lambda-theory-comparison.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 info=dict(status="passed",prior_parameter_conditions=84,operator_endpoints=len(rows),
    max_theory_trajectory_residual=max(r["theory_trajectory_max_abs_residual"] for r in rows),
    theory_scope="Absolute eta tolerance 0.01, not the new relative time tolerance. No rerun or modification of prior data.",
    original_study_status_preserved="incomplete",prior_independent_runtime_integrity_review="passed",
    prior_analysis_sha256=sha(old/"derived/analysis.json"),prior_validation_summary_sha256=sha(old/"validation-summary.json"),
    output_sha256=sha(out/"previous-lambda-theory-comparison.csv"),script_sha256=sha(__file__))
 (out/"previous-lambda-theory-audit.json").write_text(json.dumps(info,indent=2)+"\n")
 print(json.dumps(info))
if __name__=="__main__":main()
