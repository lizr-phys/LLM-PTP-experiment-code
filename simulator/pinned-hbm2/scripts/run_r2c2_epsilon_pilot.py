#!/usr/bin/env python3
"""Frozen bounded pilot collector; every selected device runs in a fresh gem5 process."""
import argparse,concurrent.futures as cf,csv,datetime as dt,hashlib,json,os,pathlib,signal,subprocess,time
ROOT=pathlib.Path(__file__).resolve().parents[1]
PY="/home/lizr/software/venvs/research-base/bin/python"
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open("rb") as f:
  for x in iter(lambda:f.read(2**20),b""):h.update(x)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
def available():return int(next(x.split()[1] for x in pathlib.Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024
def rss(pid):
 try:return int(next(x.split()[1] for x in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS:")))*1024
 except (FileNotFoundError,StopIteration):return 0
def make_cases():
 rows=[]
 def add(stage,policy,b=8,c=512,bias=.2,eps=.01,seed=7,n=32):
  name=f"b{b}-c{c}-s{seed}-d{round(bias*100)}-{policy}-e{round(eps*10000)}-r{n}"
  rows.append(dict(name=name,stage=stage,policy=policy,batch=b,context=c,bias=bias,epsilon=eps,seed=seed,samples=n,capacity=1024))
 for policy in ("reference","fixed","online"):add("core",policy)
 for eps in (.005,.01,.02,.05,.1,.2):add("core","two_stage_oracle",eps=eps)
 for eps in (.01,.05,.2):add("diagnostic","two_stage_observed",eps=eps)
 add("control","reference",b=4,c=1024)
 for eps in (.01,.2):add("control","two_stage_oracle",b=4,c=1024,eps=eps)
 for policy in ("fixed","online"):add("bias-control",policy,bias=-.2)
 for eps in (.01,.2):add("bias-control","two_stage_oracle",bias=-.2,eps=eps)
 add("bias-control","two_stage_oracle",bias=0)
 for seed in (11,23):
  add("validation","reference",seed=seed)
  for eps in (.05,.2):add("validation","two_stage_oracle",seed=seed,eps=eps)
 return rows
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True)
 p.add_argument("--stage",choices=("smoke","core","diagnostic","control","bias-control","validation"),required=True)
 p.add_argument("--workers",type=int,default=2);a=p.parse_args()
 out=pathlib.Path(a.output).resolve()
 if not out.is_relative_to(ROOT/"results") or not out.exists() or a.workers not in (1,2):raise ValueError("existing registered results/max2 workers")
 plan=json.loads((out/"plan.json").read_text());before=json.loads((out/"provenance-before.json").read_text())
 for n,h in before["original_runtime_sha256"].items():
  if sha(ROOT/n)!=h:raise ValueError("original runtime changed: "+n)
 sources=["src/paise/r2c2_epsilon.py","configs/gem5/r2c2_epsilon.py","scripts/run_r2c2_epsilon_pilot.py","tests/test_r2c2_epsilon.py"]
 runtime={n:sha(ROOT/n) for n in sources}
 if (out/"new-runtime.json").exists():
  if json.loads((out/"new-runtime.json").read_text())!=runtime:raise ValueError("new runtime changed")
 else:dump(out/"new-runtime.json",runtime)
 cases=make_cases()
 if (out/"cases-plan.json").exists():
  if json.loads((out/"cases-plan.json").read_text())["cases"]!=cases:raise ValueError("case plan changed")
 else:dump(out/"cases-plan.json",dict(registered_at=stamp(),cases=cases,unrun_stages_not_results=True))
 refs=json.loads((ROOT/"results/r2c2-closedloop-v4-20261030/references.json").read_text())
 inputs=ROOT/"results/r2c2-closedloop-20261029/inputs"
 meta={x["seed"]:x for x in before["inputs"]}
 cache=ROOT/"results/r2c2-closedloop-cache-validation-20261029/profiles"
 qualification=json.loads((cache.parent/"qualification.json").read_text())
 if qualification["status"]!="passed":raise ValueError("cache qualification")
 for n,h in qualification["source_sha256"].items():
  if sha(ROOT/n)!=h:raise ValueError("cache source changed")
 selected=[c for c in cases if c["stage"]==a.stage]
 if a.stage=="smoke":selected=[c for c in cases if c["stage"]=="core" and (c["policy"]=="reference" or (c["policy"]=="two_stage_oracle" and c["epsilon"]==.2))]
 for seed in {c["seed"] for c in selected}:
  if sha(inputs/f"seed{seed}.npz")!=meta[seed]["sha256"]:raise ValueError("fixture changed")
 def execute(c):
  cell=out/"cases"/c["name"]
  if cell.exists():
   rec=json.loads((cell/"execution.json").read_text());result=json.loads((cell/"result.json").read_text())
   if rec.get("exit_code")!=0 or rec.get("runtime")!=runtime:raise ValueError("preserve incomplete attempt")
   for n,h in rec["output_sha256"].items():
    if sha(cell/n)!=h:raise ValueError("completed evidence changed")
   return dict(name=c["name"],status=result["status"],reused_verified_pilot_result=True)
  cell.mkdir();fixture=inputs/f"seed{c['seed']}.npz";reference=pathlib.Path(refs[f"b{c['batch']}-c{c['context']}-p1024"])
  ref=json.loads(reference.read_text())
  if ref["status"]!="passed" or ref["hardware_sha256"]!=sha(ROOT/"configs/hardware/gpu_trace_512.json"):raise ValueError("reference")
  cmd=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(cell/"m5out"),str(ROOT/"configs/gem5/r2c2_epsilon.py"),
       "--root",str(ROOT),"--input",str(fixture),"--output",str(cell),"--reference",str(reference)]
  for k in ("policy","batch","context","capacity","seed","samples","bias","epsilon"):cmd+=["--"+k,str(c[k])]
  cmd+=["--max-calibration",str(plan["max_calibration_observations"])]
  if available()<1400*1024**2:raise RuntimeError("insufficient available memory before launch")
  rec=dict(started_at=stamp(),argv=cmd,cwd=str(ROOT),case=c,runtime=runtime,
    input_sha256=meta[c["seed"]]["sha256"],reference=str(reference),reference_sha256=sha(reference),
    cache_qualification_sha256=sha(cache.parent/"qualification.json"),
    boot_id=before["boot_id"],host_timeout_seconds=2400,exit_code=None)
  env={**os.environ,"PAISE_DLA_PROFILE_CACHE":str(cache),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1","PYTHONDONTWRITEBYTECODE":"1"}
  t=time.monotonic();peak=0;reason="completed"
  with (cell/"stdout.log").open("wb") as log,(cell/"memory.csv").open("w",newline="") as mf:
   mw=csv.writer(mf);mw.writerow(["wall_seconds","rss_bytes","available_bytes"])
   proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   rec["pid"]=proc.pid;dump(cell/"execution.json",rec)
   while proc.poll() is None:
    elapsed=time.monotonic()-t;resident=rss(proc.pid);mem=available();peak=max(peak,resident)
    mw.writerow([round(elapsed,2),resident,mem]);mf.flush()
    if elapsed>2400 or resident>3.8*1024**3 or mem<512*1024**2:
     reason="timeout" if elapsed>2400 else "memory_guard";os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     break
    time.sleep(1)
   rc=proc.wait()
  outputs={}
  for rel in ["result.json","observations.csv","steps.csv","events.jsonl","theory-before-sampling.json","m5out/dla-cache-audit.json"]:
   if (cell/rel).is_file():outputs[rel]=sha(cell/rel)
  rec.update(exit_code=rc,ended_at=stamp(),wall_seconds=time.monotonic()-t,peak_rss_bytes=peak,outcome=reason,output_sha256=outputs)
  dump(cell/"execution.json",rec)
  if rc:raise RuntimeError(f"case exit {rc}: {c['name']}")
  result=json.loads((cell/"result.json").read_text())
  if result["total_ticks"]!=result["exclusive_sum_ticks"]:raise ValueError("timeline")
  return dict(name=c["name"],status=result["status"],wall_seconds=rec["wall_seconds"])
 done=[];failures=[]
 def save(status):
  dump(out/("collector-"+a.stage+".json"),dict(status=status,stage=a.stage,at=stamp(),planned=len(selected),completed=len(done),done=done,failures=failures))
 save("running")
 with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(execute,c):c for c in selected}
  for f in cf.as_completed(futures):
   try:done.append(f.result())
   except Exception as ex:failures.append(dict(case=futures[f]["name"],error=str(ex)))
   save("running")
 status="passed" if not failures and len(done)==len(selected) else "failed";save(status)
 if status!="passed":raise RuntimeError("collector failed")
if __name__=="__main__":main()
