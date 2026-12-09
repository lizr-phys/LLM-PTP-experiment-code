#!/usr/bin/env python3
"""Actual paired Algorithm1 and Fig15-arm baselines, preserving the prior epsilon runs."""
import argparse,concurrent.futures as cf,json,os,pathlib,signal,subprocess,time
from run_r2c2_epsilon_pilot import ROOT,PY,sha,dump,stamp,available,rss
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args()
 out=pathlib.Path(a.output).resolve()
 if not out.is_relative_to(ROOT/"results") or not out.exists():raise ValueError("registered project study required")
 planpath=out/"paper-baseline-plan.json"
 plan=dict(registered_at=stamp(),source="PAISE HPCA2025 Algorithm1 lines22/24; explicit AS+AV Fig15 arm separately named",
    actual_cases=["paise-paper-static-b8-c512-s7-r32","paise-paper-as-av-b8-c512-s7-r32"],
    same_workload=dict(batch=8,context=512,capacity=1024,seed=7,R=32,controlled_prediction_bias=.2),
    common_resident_KV_and_warmup=True,
    performance_scope="scheduler-only fragment comparison; not full original-paper performance reproduction",
    coefficient_source="same full PIM predictor as epsilon trial; separately measured DLA split and actual initialization store",
    horizons=[32,512],actual_static_horizon=32,original_author_coefficients=False,
    speedup_definition="PAISE actual total ticks / candidate actual total ticks; includes calibration; followup-only ratio secondary",
    setup_cost_scope="shared resident PIM mirrors and warmup; original native allocation outside this controlled comparison")
 if planpath.exists():raise ValueError("baseline study already registered")
 dump(planpath,plan)
 while True:
  status=json.loads((out/"campaign.json").read_text())["status"]
  if status=="passed":break
  if status=="failed":raise RuntimeError("epsilon campaign failed")
  dump(out/"paper-baselines.json",dict(status="waiting_for_existing_max2_queue",at=stamp()))
  time.sleep(5)
 before=json.loads((out/"provenance-before.json").read_text())
 for n,h in before["original_runtime_sha256"].items():
  if sha(ROOT/n)!=h:raise ValueError("original physics changed "+n)
 runtime=json.loads((out/"new-runtime.json").read_text())
 for n,h in runtime.items():
  if sha(ROOT/n)!=h:raise ValueError("epsilon runtime changed "+n)
 for rel in ["src/paise/paper.py","src/paise/scheduler.py","src/paise/r2c2_paise_baseline.py","configs/gem5/r2c2_paise_baseline.py","scripts/run_r2c2_paise_baseline.py"]:
  runtime[rel]=sha(ROOT/rel)
 refs=json.loads((ROOT/"results/r2c2-closedloop-v4-20261030/references.json").read_text())
 reference=pathlib.Path(refs["b8-c512-p1024"]);fixture=ROOT/"results/r2c2-closedloop-20261029/inputs/seed7.npz"
 cache=ROOT/"results/r2c2-closedloop-cache-validation-20261029/profiles"
 def execute(kind):
  name="paise-paper-"+("static" if kind=="static" else "as-av")+"-b8-c512-s7-r32"
  cell=out/"cases"/name
  if cell.exists():raise ValueError("baseline cell already exists")
  cell.mkdir()
  args=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(cell/"m5out"),str(ROOT/"configs/gem5/r2c2_paise_baseline.py"),
    "--paper-kind",kind,"--root",str(ROOT),"--input",str(fixture),"--output",str(cell),"--reference",str(reference),
    "--policy","fixed","--batch","8","--context","512","--capacity","1024","--seed","7","--samples","32","--bias","0.2","--epsilon","0.01","--max-calibration","64"]
  if available()<1400*1024**2:raise RuntimeError("memory before baseline")
  rec=dict(started_at=stamp(),argv=args,cwd=str(ROOT),reference=str(reference),reference_sha256=sha(reference),
    input_sha256=sha(fixture),runtime=runtime,kind=kind,exit_code=None,source="paper Algorithm1" if kind=="static" else "paper Fig15 explicit AS+AV")
  env={**os.environ,"PAISE_DLA_PROFILE_CACHE":str(cache),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1","PYTHONDONTWRITEBYTECODE":"1"}
  begin=time.monotonic();peak=0;reason="completed"
  with (cell/"stdout.log").open("wb") as log:
   child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   rec["pid"]=child.pid;dump(cell/"execution.json",rec)
   while child.poll() is None:
    peak=max(peak,rss(child.pid))
    if time.monotonic()-begin>2400 or peak>3.8*1024**3 or available()<512*1024**2:
     reason="resource_guard";os.killpg(child.pid,signal.SIGTERM)
     try:child.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
     break
    time.sleep(1)
   rc=child.wait()
  outputs={rel:sha(cell/rel) for rel in ["result.json","runtime-result-before-policy-label.json","paper-decisions.json","observations.csv","steps.csv","events.jsonl","theory-before-sampling.json","m5out/dla-cache-audit.json"] if (cell/rel).is_file()}
  rec.update(exit_code=rc,ended_at=stamp(),wall_seconds=time.monotonic()-begin,peak_rss_bytes=peak,outcome=reason,output_sha256=outputs)
  dump(cell/"execution.json",rec)
  if rc:raise RuntimeError("baseline failed: "+name)
  r=json.loads((cell/"result.json").read_text())
  if r["status"]!="passed" or r["total_ticks"]!=r["exclusive_sum_ticks"]:raise ValueError("baseline validity")
  return dict(case=name,status="passed",wall_seconds=rec["wall_seconds"],policy=r["policy"])
 done=[];failures=[];dump(out/"paper-baselines.json",dict(status="running",planned=2,completed=0))
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  jobs={pool.submit(execute,k):k for k in ["static","as_av"]}
  for f in cf.as_completed(jobs):
   try:done.append(f.result())
   except Exception as e:failures.append(dict(kind=jobs[f],error=str(e)))
   dump(out/"paper-baselines.json",dict(status="running",planned=2,completed=len(done),done=done,failures=failures,at=stamp()))
 status="passed" if len(done)==2 and not failures else "failed"
 dump(out/"paper-baselines.json",dict(status=status,planned=2,completed=len(done),done=done,failures=failures,at=stamp()))
 if failures:raise RuntimeError(str(failures))
if __name__=="__main__":main()
