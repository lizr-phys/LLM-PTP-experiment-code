#!/usr/bin/env python3
"""Extend only a failed B2 reference under unchanged precision and eta criteria."""
import argparse,datetime,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from run_r2c2_bias import ROOT,PYTHON,guard,sha,dump,snapshot,available,rss
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args();out=Path(a.study).resolve()
 if not out.is_relative_to(ROOT/"results"):p.error("Invalid study")
 recovery=out/"supplemental-b2-ref1280";recovery.mkdir(exist_ok=True)
 origin=out/"calibration/b2";started=time.monotonic()
 # This policy is recorded before viewing a final B2 calibration outcome.
 policy=dict(trigger="only B2 calibration_precision_gate_failed at 1024 reference observations",
    reference_samples=1280,quarter_relative_spread_gate=.002,
    formal_samples=512,epsilon_relative_mean_time=.01,hold=8,
    primary_theory_predictions_unchanged=True,original_failed_data_preserved=True,
    queue_policy="wait for original B4 paired case to complete; at most one recovery simulator plus the remaining B8",
    created_utc=now())
 if not (recovery/"policy.json").exists():dump(recovery/"policy.json",policy)
 while True:
  if time.monotonic()-started>8*3600:raise RuntimeError("Calibration outcome wait exceeded eight hours")
  if (origin/"result.json").exists() and (origin/"execution.json").exists():
   old=read(origin/"result.json");rec=read(origin/"execution.json")
   if "exit_code" in rec:
    if old["status"]=="passed" and rec["exit_code"]==0:
     dump(recovery/"study.json",dict(status="not_needed",reason="Original B2 reference passed",at=now()));print("RECOVERY_NOT_NEEDED");return
    if old["status"]!="calibration_precision_gate_failed" or rec["exit_code"]==0:
     raise RuntimeError("Unexpected B2 failure; do not mask it")
    if old["samples"]!=1024 or old["calibration_precision_gate"]!=.002 or max(old["quarter_relative_spread"].values())<=.002:
     raise RuntimeError("Unexpected calibration protocol")
    break
  time.sleep(10)
 oldfailure=dict(result_sha256=sha(origin/"result.json"),execution_sha256=sha(origin/"execution.json"),
    timing_sha256=sha(origin/"timing.csv"),feedback_sha256=sha(origin/"feedback.csv"),
    quarter_relative_spread=old["quarter_relative_spread"],exit_code=rec["exit_code"])
 dump(recovery/"original-failure-evidence.json",oldfailure)
 # No additional simulator is started while two original cases own the VM slots.
 while True:
  if time.monotonic()-started>8*3600:raise RuntimeError("Queue wait exceeded eight hours")
  f=out/"paired/b4/execution.json"
  if f.exists():
   v=read(f)
   if "exit_code" in v:
    if v["exit_code"]!=0:raise RuntimeError("Original B4 failed; stop extension")
    break
  st=read(out/"study.json") if (out/"study.json").exists() else {}
  if st.get("ended_at"):raise RuntimeError("Original queue ended before B4 qualification")
  time.sleep(10)
 original_before=read(out/"provenance-before.json")
 before=dict(**snapshot(),guard=guard(out),recovery_source_sha256=sha(__file__))
 if before["guard"]!=original_before["guard"]:raise RuntimeError("Runtime changed before reference extension")
 dump(recovery/"provenance-before.json",before)
 plan=dict(batch=2,reference_samples=1280,warmup=8,formal_samples=512,window=8,hold=8,
   epsilon_relative_mean_time=.01,lambda_values=[.7,.8,.9],
   bias_percent=[-80,-50,-30,-20,-10,-5,0,5,10,20,30,50,80],
   reason="1024-reference calibration failed predefined 0.2% quarter consistency. Extend sample length; retain original failure and all primary criteria.",
   adjustment_before_B2_formal_feedback=True,initial_theory_csv_sha256=sha(out/"theory-preregistered.csv"))
 if (recovery/"plan.json").exists() and read(recovery/"plan.json")!=plan:raise RuntimeError("Extension plan changed")
 dump(recovery/"plan.json",plan)
 def execute(name,mode,n,bias=None):
  folder=recovery/name;folder.mkdir(parents=True,exist_ok=True);rp=folder/"execution.json"
  if rp.exists():
   v=read(rp)
   if v.get("exit_code")!=0:raise RuntimeError("Preserve incomplete extension "+name)
   for key,file in (("result_sha256","result.json"),("timing_sha256","timing.csv"),("feedback_sha256","feedback.csv")):
    if sha(folder/file)!=v[key]:raise RuntimeError("Extension resume hash mismatch")
   return v
  argv=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(folder/"m5out"),
    str(ROOT/"configs/gem5/r2c2_bias.py"),"--root",str(ROOT),"--input",str(out/"input-b2.npz"),
    "--output",str(folder),"--mode",mode,"--samples",str(n)]
  if mode!="calibration":argv+=["--calibration",str(recovery/"calibration/result.json")]
  if bias is not None:argv+=["--lambda-value","0.8","--bias-percent",str(bias)]
  receipt=dict(name=str(folder.relative_to(out)),batch=2,mode=mode,argv=argv,cwd=str(ROOT),
      started_at=now(),timeout_seconds=3600,seed=7,input_sha256=sha(out/"input-b2.npz"),
      host_time_is_not_simulated_latency=True,reference_extension=True)
  if available()<1024**3:raise RuntimeError("Less than 1GiB available")
  begin=time.monotonic();peak=0;reason="completed"
  import csv
  with (folder/"stdout.log").open("wb") as log,(folder/"memory.csv").open("w",newline="") as mem:
   w=csv.writer(mem);w.writerow(["wall_seconds","rss_bytes","mem_available_bytes"])
   proc=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
      start_new_session=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
   receipt["pid"]=proc.pid;dump(rp,receipt)
   while proc.poll() is None:
    elapsed=time.monotonic()-begin;res=rss(proc.pid);avail=available();peak=max(peak,res)
    w.writerow([round(elapsed,3),res,avail]);mem.flush()
    if elapsed>3600 or res>int(4.5*1024**3) or avail<512*1024**2:
     reason="timeout" if elapsed>3600 else "memory_guard";os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     break
    time.sleep(1)
   rc=proc.wait()
  receipt.update(exit_code=rc,ended_at=now(),wall_seconds=time.monotonic()-begin,peak_rss_bytes=peak,outcome=reason)
  dump(rp,receipt)
  if rc or not (folder/"result.json").exists():raise RuntimeError("Reference extension process failed "+name)
  result=read(folder/"result.json")
  if result["status"]!="passed" or result["input_sha256"]!=sha(out/"input-b2.npz"):raise RuntimeError("Unqualified extension result")
  receipt.update(result_sha256=sha(folder/"result.json"),timing_sha256=sha(folder/"timing.csv"),
      feedback_sha256=sha(folder/"feedback.csv"),independent_bitwise_checks=result["independent_bitwise_checks"])
  dump(rp,receipt);print("EXTENSION_COMPLETE",name,round(receipt["wall_seconds"],1),flush=True);return receipt
 receipts=[]
 for name,mode,n,bias in (("calibration","calibration",1280,None),("paired","paired",512,None),
       ("spot-bias-80","single",64,-80),("spot-bias+80","single",64,80)):
  receipts.append(execute(name,mode,n,bias))
  dump(recovery/"study.json",dict(status="running",completed=receipts,updated_at=now()))
 after=dict(**snapshot(),guard=guard(out),recovery_source_sha256=sha(__file__))
 after["runtime_unchanged"]=after["guard"]==before["guard"] and after["recovery_source_sha256"]==before["recovery_source_sha256"]
 dump(recovery/"provenance-after.json",after)
 if not after["runtime_unchanged"]:raise RuntimeError("Extension runtime source changed")
 dump(recovery/"study.json",dict(status="passed",completed=receipts,ended_at=now(),
     independent_bitwise_checks=sum(r["independent_bitwise_checks"] for r in receipts)))
 # Wait for the original B8 to finish, retaining its original incomplete label.
 while True:
  original=read(out/"study.json")
  if original.get("ended_at"):break
  if time.monotonic()-started>8*3600:raise RuntimeError("Original queue wait exceeded eight hours")
  time.sleep(15)
 if original["status"]!="incomplete" or len(original["failures"])!=1 or original["failures"][0]["batch"]!=2:
  raise RuntimeError("Unexpected original queue outcome")
 original_after=read(out/"provenance-after.json")
 if not original_after["runtime_inputs_binary_unchanged"] or guard(out)!=original_before["guard"]:
  raise RuntimeError("Original source/binary/input guard failed")
 paths={}
 for b in (1,2,4,8):
  paths[str(b)]=dict(calibration=f"calibration/b{b}",paired=f"paired/b{b}",spots={})
  if b==1:paths[str(b)]["spots"]={str(d):f"spot/b1-bias{d:+d}" for d in (-80,80)}
 paths["2"]=dict(calibration="supplemental-b2-ref1280/calibration",paired="supplemental-b2-ref1280/paired",
    spots={str(d):f"supplemental-b2-ref1280/spot-bias{d:+d}" for d in (-80,80)})
 validated=[];checks=0
 for b,groups in paths.items():
  rels=[groups["calibration"],groups["paired"],*groups["spots"].values()]
  for rel in rels:
   f=out/rel;r=read(f/"result.json");e=read(f/"execution.json")
   if r["status"]!="passed" or e.get("exit_code")!=0 or int(b)!=r["batch"]:raise RuntimeError("Combined result invalid")
   for key,name in (("result_sha256","result.json"),("timing_sha256","timing.csv"),("feedback_sha256","feedback.csv")):
    if e[key]!=sha(f/name):raise RuntimeError("Combined raw data hash changed")
   if r["input_sha256"]!=sha(out/f"input-b{b}.npz"):raise RuntimeError("Combined input changed")
   checks+=r["independent_bitwise_checks"];validated.append(rel)
 attempted=[]
 for f in out.rglob("result.json"):
  r=read(f)
  if r.get("mode") in ("calibration","paired","single"):attempted.append(r)
 resolution=dict(status="passed",at=now(),reason=plan["reason"],case_paths=paths,
    original_study_status="incomplete",original_study_sha256=sha(out/"study.json"),
    original_provenance_after_sha256=sha(out/"provenance-after.json"),
    original_failed_calibration_preserved=True,original_failed_calibration=oldfailure,
    extension_study_sha256=sha(recovery/"study.json"),
    extension_provenance_after_sha256=sha(recovery/"provenance-after.json"),
    runtime_inputs_binary_unchanged=True,primary_theory_and_epsilon_unchanged=True,
    reference_samples_by_batch={"1":1024,"2":1280,"4":1024,"8":1024},
    validated_physical_processes=len(validated),validated_cases=validated,
    attempted_physical_processes=len(attempted),independent_bitwise_checks=checks,
    attempted_independent_bitwise_checks=sum(r["independent_bitwise_checks"] for r in attempted),
    theory_preregistered_sha256=sha(out/"theory-preregistered.csv"))
 if len(validated)!=12:raise RuntimeError("Missing qualified processes")
 dump(out/"validation-summary.json",resolution)
 script=ROOT/"scripts/analyze_r2c2_bias.py";argv=[PYTHON,str(script),"--study",str(out)]
 receipt=dict(argv=argv,cwd=str(ROOT),started_at=now(),analysis_source_sha256=sha(script),
      validated_resolution_sha256=sha(out/"validation-summary.json"))
 with (out/"analysis-recovery.log").open("w") as log:
  r=subprocess.run(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
      env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
 receipt.update(exit_code=r.returncode,ended_at=now());dump(out/"analysis-recovery-execution.json",receipt)
 if r.returncode:raise RuntimeError("Combined analysis failed; preserve analysis-recovery.log")
 print("REFERENCE_EXTENSION_AND_ANALYSIS_COMPLETE",now(),flush=True)
if __name__=="__main__":main()
