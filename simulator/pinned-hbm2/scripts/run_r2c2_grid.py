#!/usr/bin/env python3
"""Run independently measured lambda x batch cells with bounded Linux processes."""
import argparse,concurrent.futures as cf,csv,datetime as dt,hashlib,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON="/home/lizr/software/venvs/research-base/bin/python"
LOCK=threading.Lock()
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def dump(path,value):
 p=Path(path);q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n");q.replace(p)
def capture(argv):return subprocess.run(argv,cwd=ROOT,capture_output=True,text=True,check=True).stdout
def available():
 return int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024
def rss(pid):
 try:return int(next(x.split()[1] for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS:")))*1024
 except (FileNotFoundError,StopIteration):return 0
def guard_files():
 names=capture(["git","ls-files","-z","src","configs","tests","scripts"]).split("\0")
 files={n:sha(ROOT/n) for n in names if n and (ROOT/n).is_file()}
 files["vendor/gem5-pim/build/X86/gem5.opt"]=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
 return files
def snapshot():
 return {"git_head":capture(["git","rev-parse","HEAD"]).strip(),
 "branch":capture(["git","branch","--show-current"]).strip(),
 "git_status":capture(["git","status","--porcelain=v1"]),
 "python":sys.version,"cpu_count":os.cpu_count(),"kernel":capture(["uname","-a"]).strip(),
 "versions":{p:__import__(p).__version__ for p in ("numpy","scipy","matplotlib")}}
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--resume",action="store_true")
 p.add_argument("--workers",type=int,default=2);a=p.parse_args()
 if sys.platform!="linux":p.error("Run directly on Ubuntu")
 if not 1<=a.workers<=2:p.error("Use at most two workers in this 4-vCPU shared VM")
 out=Path(a.output).resolve()
 if not out.is_relative_to(ROOT/"results") or not (out/"inputs.json").exists():p.error("Prepare inputs first")
 plan={"lambda_hundredths":list(range(70,91)),"batches":[1,2,4,8],"context":128,"kv_capacity":128,
 "seed":7,"warmup":8,"calibration_observations":128,"samples_per_lambda":96,"window":8,
 "eta_initial":1.0,"target_ratio_controlled":1.5,"absolute_eta_tolerance":0.01,"consecutive_hold":8,
 "stability_metric":"first confirmation after 8 consecutive eligible EMA updates; observations also reported",
 "maximum_ema_updates":89,"replicates_per_cell":1,"workers":a.workers,
 "measurement":"fresh gem5 process and actual PIM for every lambda x batch cell; online eta updates",
 "calibration":"one new shared frozen PIM reference run per batch before the lambda sweep; no sample replay",
 "scope":"fixed pretrained GPT2 layer0 AS/AV, S128, KV128; no online placement decisions, ATU, or full LLM-PTP",
 "figures":"PCHIP guide only between contiguous uncensored actual lambda points; no imputed stable counts"}
 source_names=["src/paise/r2c2_grid.py","src/paise/r2c2_feedback.py",
               "configs/gem5/r2c2_grid.py","scripts/run_r2c2_grid.py"]
 sources={n:sha(ROOT/n) for n in source_names}
 input_hashes={f"input-b{b}.npz":sha(out/f"input-b{b}.npz") for b in plan["batches"]}
 if (out/"plan.json").exists():
  if not a.resume:p.error("Existing plan: use --resume; existing data are never overwritten")
  if json.loads((out/"plan.json").read_text())!=plan:raise ValueError("Plan differs from frozen study")
  meta=json.loads((out/"provenance-before.json").read_text())
  if meta["sources"]!=sources or meta["inputs"]!=input_hashes or meta["guard"]!=guard_files():
   raise ValueError("Source/input/baseline changed since first launch")
 else:
  if a.resume:p.error("No existing plan to resume")
  dump(out/"plan.json",plan)
  dump(out/"provenance-before.json",{"recorded_at":now(),**snapshot(),"sources":sources,
       "inputs":input_hashes,"guard":guard_files()})
 def execute(name,b,lam,warm,ref,samples,window,protocol="prepared",calibration=None):
  cell=out/name
  if (cell/"execution.json").exists():
   prior=json.loads((cell/"execution.json").read_text())
   if prior.get("exit_code")==0 and (cell/"result.json").exists():
    return {"name":name,**prior,"resumed_verified":True}
   raise RuntimeError("Preserve failed evidence and choose a new explicit study: "+str(cell))
  cell.mkdir(parents=True,exist_ok=True)
  cmd=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(cell/"m5out"),
       str(ROOT/"configs/gem5/r2c2_grid.py"),"--root",str(ROOT),"--input",str(out/f"input-b{b}.npz"),
       "--output",str(cell),"--lambda-value",str(lam),"--warmup",str(warm),
       "--reference",str(ref),"--samples",str(samples),"--window",str(window),
       "--kv-capacity","128","--protocol",protocol]
  if calibration:cmd+=["--calibration",str(calibration)]
  receipt={"name":name,"batch":b,"lambda":lam,"argv":cmd,"cwd":str(ROOT),"started_at":now(),
      "timeout_seconds":1200,"seed":7,"seed_consumption":"fixed qualified pretrained fixture; no RNG in repeat",
      "input_sha256":input_hashes[f"input-b{b}.npz"],"source_sha256":sources,
      "wall_time_is_not_simulated_performance":True}
  if available()<1024**3:raise RuntimeError("Less than 1GiB available before launch")
  begin=time.monotonic();peak=0;exit_reason="completed"
  with (cell/"stdout.log").open("wb") as log,(cell/"memory.csv").open("w",newline="") as mem:
   mw=csv.writer(mem);mw.writerow(["elapsed_wall_seconds","rss_bytes","mem_available_bytes"])
   proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
              env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
   receipt["pid"]=proc.pid;dump(cell/"execution.json",receipt)
   while proc.poll() is None:
    elapsed=time.monotonic()-begin;resident=rss(proc.pid);avail=available();peak=max(peak,resident)
    mw.writerow([round(elapsed,3),resident,avail]);mem.flush()
    if elapsed>1200 or resident>int(4.5*1024**3) or avail<512*1024**2:
     exit_reason="timeout" if elapsed>1200 else "memory_guard"
     os.killpg(proc.pid,signal.SIGTERM)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
     break
    time.sleep(1)
   rc=proc.wait()
  receipt.update(exit_code=rc,outcome=exit_reason,ended_at=now(),
           wall_seconds=time.monotonic()-begin,peak_rss_bytes=peak)
  dump(cell/"execution.json",receipt)
  if rc!=0 or not (cell/"result.json").exists():raise RuntimeError(f"Failed {name}: exit={rc}, {exit_reason}")
  r=json.loads((cell/"result.json").read_text())
  if r["status"]!="passed" or r["input_sha256"]!=input_hashes[f"input-b{b}.npz"]:
   raise RuntimeError("Invalid child result")
  receipt["result_sha256"]=sha(cell/"result.json");receipt["samples_sha256"]=sha(cell/"samples.csv")
  dump(cell/"execution.json",receipt)
  with LOCK:print("CELL_COMPLETE",name,round(receipt["wall_seconds"],1),r["independent_bitwise_checks"],flush=True)
  return receipt
 # Verify original vs host-cached path with the final KV128 protocol at both batch extremes.
 for b in (1,8):
  names=[f"equivalence/b{b}-{p}" for p in ("prepared","original")]
  for name,protocol in zip(names,("prepared","original")):
   execute(name,b,.8,2,4,8,2,protocol)
  tables=[list(csv.DictReader((out/n/"samples.csv").open())) for n in names]
  fields=("pim_service_ticks","kernel_ticks","operator_ticks","eta","numerical_bitwise_passed")
  if len(tables[0])!=len(tables[1]) or any(any(x[k]!=y[k] for k in fields) for x,y in zip(*tables)):
   raise RuntimeError("Prepared and original protocols differ")
  dump(out/f"equivalence-b{b}.json",{"passed":True,"compared_rows":len(tables[0]),
       "fields":fields,"prepared_samples_sha256":sha(out/names[0]/"samples.csv"),
       "original_samples_sha256":sha(out/names[1]/"samples.csv"),"kv_capacity":128})
 print("EQUIVALENCE_GATE_PASSED",flush=True)
 with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
  calibration=[pool.submit(execute,f"calibration/b{b}",b,.8,8,128,0,8) for b in (1,2,4,8)]
  cal_receipts=[f.result() for f in calibration]
 dump(out/"calibration-receipts.json",cal_receipts)
 # Frozen long references are shared; each lambda cell below executes new PIM samples.
 study={"started_or_resumed_at":now(),"planned_cells":84,"completed_cells":[],"failures":[],"status":"running"}
 if a.resume and (out/"study.json").exists():study=json.loads((out/"study.json").read_text())
 def run_cell(b,h):
  return execute(f"cells/b{b}/lambda-{h:03}",b,h/100,8,0,96,8,
                 calibration=out/f"calibration/b{b}/result.json")
 with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(run_cell,b,h):(b,h) for h in range(70,91) for b in (2,1,4,8)}
  for f in cf.as_completed(futures):
   b,h=futures[f]
   try:
    rec=f.result()
    study["completed_cells"]=[x for x in study["completed_cells"] if x["name"]!=rec["name"]]+[rec]
   except Exception as e:study["failures"].append({"batch":b,"lambda_hundredths":h,"error":str(e)})
   study["updated_at"]=now();dump(out/"study.json",study)
   print("STUDY_PROGRESS",len(study["completed_cells"]),84,"failures",len(study["failures"]),flush=True)
 after={"recorded_at":now(),**snapshot(),"sources":{n:sha(ROOT/n) for n in source_names},
        "inputs":{n:sha(out/n) for n in input_hashes},"guard":guard_files()}
 before=json.loads((out/"provenance-before.json").read_text())
 after["baseline_inputs_sources_unchanged"]=(after["guard"]==before["guard"] and
          after["sources"]==before["sources"] and after["inputs"]==before["inputs"])
 dump(out/"provenance-after.json",after)
 study["status"]="passed" if len(study["completed_cells"])==84 and not study["failures"] and after["baseline_inputs_sources_unchanged"] else "incomplete"
 study["ended_at"]=now();dump(out/"study.json",study)
 print("GRID_FINAL",study["status"],len(study["completed_cells"]),flush=True)
 return 0 if study["status"]=="passed" else 1
if __name__=="__main__":raise SystemExit(main())
