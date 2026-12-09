#!/usr/bin/env python3
"""Record new raw PIM timings and paired online bias feedback, with strict provenance."""
import argparse,concurrent.futures as cf,csv,datetime as dt,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON="/home/lizr/software/venvs/research-base/bin/python"
BATCHES=(1,2,4,8)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for v in iter(lambda:f.read(4*1024**2),b""):h.update(v)
 return h.hexdigest()
def dump(p,v):
 p=Path(p);q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+"\n");q.replace(p)
def snapshot():
 command=lambda argv:subprocess.run(argv,cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()
 return dict(at=now(),head=command(["git","rev-parse","HEAD"]),branch=command(["git","branch","--show-current"]),
    git_status=command(["git","status","--short"]),python=sys.version,
    libraries={n:__import__(n).__version__ for n in ("numpy","scipy","matplotlib")})
def available():return int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024
def rss(pid):
 try:return int(next(x.split()[1] for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS:")))*1024
 except (FileNotFoundError,StopIteration):return 0
def guard(out):
 names=[p for d in ("src/paise","configs/hardware") for p in (ROOT/d).rglob("*") if p.is_file() and p.suffix in (".py",".json")]
 names += [ROOT/"configs/gem5/r2c2_bias.py",ROOT/"scripts/run_r2c2_bias.py",ROOT/"vendor/gem5-pim/build/X86/gem5.opt"]
 hw=json.loads((ROOT/"configs/hardware/gpu_trace_512.json").read_text())["pim"]
 names += [ROOT/hw[n] for n in ("device_ini","system_ini")]
 names += [out/f"input-b{b}.npz" for b in BATCHES]
 return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(names))}
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--workers",type=int,default=2)
 p.add_argument("--stage",choices=("main","all"),default="all");p.add_argument("--resume",action="store_true");a=p.parse_args()
 out=Path(a.output).resolve()
 if sys.platform!="linux" or not out.is_relative_to(ROOT/"results") or a.workers not in (1,2):p.error("Invalid execution environment")
 out.mkdir(parents=True,exist_ok=True)
 # Use qualified frozen tensors, not historical timings or historical eta rows.
 source=ROOT/"results/r2c2-lambda-batch-20261024";meta=json.loads((source/"inputs.json").read_text())
 for b in BATCHES:
  src=source/f"input-b{b}.npz";expected=next(x["fixture_sha256"] for x in meta if x["batch"]==b)
  if sha(src)!=expected:raise ValueError("Qualified fixture changed")
  target=out/src.name
  if not target.exists():target.write_bytes(src.read_bytes())
  if sha(target)!=expected:raise ValueError("Copied fixture differs")
 plan=dict(bias_percent=[-80,-50,-30,-20,-10,-5,0,5,10,20,30,50,80],
   lambdas=[.7,.8,.9],batches=list(BATCHES),samples=512,calibration=1024,warmup=8,window=8,
   eta_initial=1,epsilon_relative_time=.01,hold=8,context=128,kv_capacity=128,seed=7,
   planned_parameter_conditions=156,planned_operator_endpoints=312,
   measurement="Paired online feedback branches share new actual PIM measurements per batch; not 156 independent runs",
   spot_checks=[dict(batch=b,lambda_value=.8,bias_percent=d,samples=64) for b in (1,2) for d in (-80,80)],
   difference_from_initial_proposal="Shared actual timing streams isolate bias and remove between-run timing as a confound. Independent fresh-process prefix checks validate the shared-chain implementation.")
 if (out/"plan.json").exists():
  if not a.resume:p.error("Use --resume; never overwrite an existing study")
  if json.loads((out/"plan.json").read_text())!=plan:raise ValueError("Plan changed")
  before=json.loads((out/"provenance-before.json").read_text())
  if before["guard"]!=guard(out):raise ValueError("Runtime source, binary, config or input changed")
 else:
  dump(out/"plan.json",plan);dump(out/"provenance-before.json",dict(**snapshot(),guard=guard(out)))
 def execute(name,b,mode,samples,delta=None):
  cell=out/name;cell.mkdir(parents=True,exist_ok=True)
  recpath=cell/"execution.json"
  if recpath.exists():
   rec=json.loads(recpath.read_text())
   if rec.get("exit_code")!=0 or not (cell/"result.json").exists():raise RuntimeError("Preserve incomplete evidence: "+name)
   if sha(cell/"result.json")!=rec["result_sha256"] or sha(cell/"timing.csv")!=rec["timing_sha256"] or sha(cell/"feedback.csv")!=rec["feedback_sha256"]:raise ValueError("Resumed evidence differs")
   return rec
  cmd=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(cell/"m5out"),str(ROOT/"configs/gem5/r2c2_bias.py"),
      "--root",str(ROOT),"--input",str(out/f"input-b{b}.npz"),"--output",str(cell),"--mode",mode,"--samples",str(samples)]
  if mode!="calibration":cmd+=["--calibration",str(out/f"calibration/b{b}/result.json")]
  if delta is not None:cmd+=["--bias-percent",str(delta),"--lambda-value","0.8"]
  rec=dict(name=name,batch=b,mode=mode,argv=cmd,cwd=str(ROOT),started_at=now(),seed=7,
       seed_usage="Fixed pretrained fixture; no stochastic simulator input changes",timeout_seconds=3600,
       host_time_is_not_simulated_latency=True,input_sha256=sha(out/f"input-b{b}.npz"))
  if available()<1024**3:raise RuntimeError("Less than 1GiB available")
  start=time.monotonic();peak=0;reason="completed"
  with (cell/"stdout.log").open("wb") as log,(cell/"memory.csv").open("w",newline="") as mem:
   mw=csv.writer(mem);mw.writerow(["wall_seconds","rss_bytes","mem_available_bytes"])
   proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
       env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
   rec["pid"]=proc.pid;dump(recpath,rec)
   while proc.poll() is None:
    elapsed=time.monotonic()-start;resident=rss(proc.pid);avail=available();peak=max(peak,resident)
    mw.writerow([round(elapsed,3),resident,avail]);mem.flush()
    if elapsed>3600 or resident>int(4.5*1024**3) or avail<512*1024**2:
     reason="timeout" if elapsed>3600 else "memory_guard";os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     break
    time.sleep(1)
   rc=proc.wait()
  rec.update(exit_code=rc,ended_at=now(),wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,outcome=reason)
  dump(recpath,rec)
  if rc or not (cell/"result.json").exists():raise RuntimeError(f"{name}: rc={rc} {reason}")
  result=json.loads((cell/"result.json").read_text())
  if result["status"]!="passed":raise RuntimeError(f"{name}: {result['status']}")
  rec.update(result_sha256=sha(cell/"result.json"),timing_sha256=sha(cell/"timing.csv"),
       feedback_sha256=sha(cell/"feedback.csv"),independent_bitwise_checks=result["independent_bitwise_checks"])
  dump(recpath,rec);print("BIAS_CELL_COMPLETE",name,round(rec["wall_seconds"],1),flush=True)
  return rec
 receipts=[];failures=[]
 def batch_job(b):
  rec=[execute(f"calibration/b{b}",b,"calibration",1024),execute(f"paired/b{b}",b,"paired",512)]
  if b in (1,2):
   for d in (-80,80):rec.append(execute(f"spot/b{b}-bias{d:+d}",b,"single",64,d))
  return rec
 # Main case first, then the robustness cases; at most two real simulator workers.
 try:receipts+=batch_job(1)
 except Exception as e:failures.append(dict(batch=1,error=str(e)))
 dump(out/"study.json",dict(status="main_passed" if not failures else "incomplete",completed=receipts,failures=failures,updated_at=now()))
 if not failures and a.stage=="all":
  with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
   futures={pool.submit(batch_job,b):b for b in (2,4,8)}
   for f in cf.as_completed(futures):
    try:receipts+=f.result()
    except Exception as e:failures.append(dict(batch=futures[f],error=str(e)))
    dump(out/"study.json",dict(status="running",completed=receipts,failures=failures,updated_at=now()))
 before=json.loads((out/"provenance-before.json").read_text())
 after=dict(**snapshot(),guard=guard(out))
 after["runtime_inputs_binary_unchanged"]=after["guard"]==before["guard"]
 dump(out/"provenance-after.json",after)
 expected=12 if a.stage=="all" else 4
 success=not failures and len(receipts)==expected and after["runtime_inputs_binary_unchanged"]
 dump(out/"study.json",dict(status="passed" if success else "incomplete",stage=a.stage,completed=receipts,
    failures=failures,independent_bitwise_checks=sum(r["independent_bitwise_checks"] for r in receipts),
    planned_parameter_conditions=156,ended_at=now()))
 print("BIAS_FINAL",success,len(receipts),flush=True)
 return 0 if success else 1
if __name__=="__main__":raise SystemExit(main())
