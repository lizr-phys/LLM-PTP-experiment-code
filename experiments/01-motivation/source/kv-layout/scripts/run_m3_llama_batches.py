#!/usr/bin/env python3
"""Bounded source generation followed by full32-layer Llama M3 pairs."""
import argparse,json,os,subprocess,sys,time,datetime,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from paise.motivation import read_json,dump_json,sha
from run_m1_llama import proc_table,descendants,meminfo
PY="/home/lizr/software/venvs/research-base/bin/python"
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",default="results/m3-llama-batches-20261024")
 a=p.parse_args()
 if sys.platform!="linux":p.error("Ubuntu only")
 out=(ROOT/a.output_dir).resolve()
 if not out.is_relative_to(ROOT):p.error("Stay inside PAISE")
 out.mkdir(parents=True,exist_ok=False)
 cfgpath=ROOT/"configs/experiments/m3_llama_batches_20261024.json";cfg=read_json(cfgpath)
 state=dict(status="running",stage="waiting_for_gpt8_full_source",config=cfg,jobs=[],sources={},pairs={},
    executed_batches=[1,2,4],reused_batches=[],llm_ptp_status="waiting_for_user_mapping_rules")
 def save():dump_json(out/"study.json",state)
 def execute(label,argv):
  argv=[PY,str(ROOT/"scripts/run_logged.py"),"--label","m3llama-"+label,"--timeout",str(cfg["limits"]["per_run_seconds"]),
        "--seed","7","--config",str(cfgpath),"--",*argv]
  item=dict(label=label,argv=argv,log=str(out/(label+".log")),status="running")
  state["jobs"].append(item);save();start=time.monotonic()
  with Path(item["log"]).open("w") as f:
   job=subprocess.Popen(argv,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
        env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
  item["pid"]=job.pid;available,swap_start=meminfo();peak=0;low=0;samples=0
  sample_path=out/"memory-samples.jsonl"
  guard=None
  while job.poll() is None:
   table=proc_table();members=descendants(job.pid,table)
   rss=sum(table[x]["rss_kib"] for x in members);available,swap_used=meminfo()
   growth=max(0,swap_used-swap_start);peak=max(peak,rss);samples+=1
   row=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),label=label,tree_rss_kib=rss,mem_available_kib=available,swap_growth_kib=growth)
   with sample_path.open("a") as f:f.write(json.dumps(row)+"\n")
   item["memory"]=dict(peak_sampled_tree_rss_kib=peak,mem_available_kib=available,samples=samples);save()
   low=low+1 if available<cfg["limits"]["min_available_mib"]*1024 or growth>cfg["limits"]["max_swap_growth_mib"]*1024 else 0
   if low>=2:
    guard=dict(reason="existing host memory/swap guard",last_sample=row)
    groups=[]
    for member in members:
     try:
      if member!=job.pid and os.getpgid(member)==member:groups.append(member)
     except ProcessLookupError:pass
    for group in groups:
     try:os.killpg(group,signal.SIGTERM)
     except ProcessLookupError:pass
    try:job.wait(timeout=10)
    except subprocess.TimeoutExpired:
     for group in groups+[job.pid]:
      try:os.killpg(group,signal.SIGKILL)
      except ProcessLookupError:pass
     job.wait()
    dump_json(out/(label+"-resource-stop.json"),guard);break
   time.sleep(cfg["limits"]["memory_sample_seconds"])
  item.update(exit_code=job.wait(),wall_seconds=time.monotonic()-start,status="resource_stopped" if guard else "passed" if job.returncode==0 else "failed")
  save()
  if guard or job.returncode:raise RuntimeError("Stopped "+label+"; preserve actual logs and resource receipt")
  print("M3_LLAMA_DONE",label,"wall",round(item["wall_seconds"],2),flush=True)
 save()
 try:
  gp=ROOT/cfg["wait_for_gpt8_study"]
  while True:
   if gp.exists():
    g=read_json(gp)
    if any(j["label"]=="source-b8" and j["status"]=="passed" for j in g["jobs"]):break
    if g["status"]=="stopped":raise RuntimeError("GPT8 source queue stopped; review before new concurrent work")
   time.sleep(30)
  state["stage"]="generating_calibrated_sources";save()
  for batch in [1,2,4]:
   case=cfg["sources"][str(batch)];target=out/f"source-b{batch}"
   argv=[PY,str(ROOT/"scripts/export_llama_m3_source.py"),"--donor",case["gpu_donor"],"--output-dir",str(target)]
   if case.get("physical_calibration"):argv += ["--validate-physical",case["physical_calibration"]]
   execute(f"source-b{batch}",argv)
   state["sources"][str(batch)]=str(target);save()
   evidence=read_json(target/"calibration.json")
   if batch in [1,2] and evidence["status"]!="matched_physical_full_model":raise ValueError("Physical-source calibration failed")
   if not evidence["all_prompts_distinct"] or not all(evidence["nonzero_k_by_request"]) or not all(evidence["nonzero_v_by_request"]):raise ValueError("Actual source requests missing")
  state["stage"]="waiting_for_gpt8_and_alignment_worker";save()
  ready=out/"worker-ready.json"
  while True:
   g=read_json(gp)
   if g["status"]=="stopped":raise RuntimeError("GPT8 queue stopped; preserve source exports")
   if g["status"]=="paired_simulations_completed" and ready.exists():break
   time.sleep(30)
  binding=read_json(ready)
  if binding["worker_sha256"]!=sha(ROOT/"src/paise/motivation_worker.py") or binding["alignment_ms"]!=100:raise ValueError("Worker readiness/source binding differs")
  state["worker_binding"]=binding;state["stage"]="physical_PIM_replays";save()
  binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
  for batch in [1,2,4]:
   state["pairs"][str(batch)]={};save()
   for layout in cfg["layouts"]:
    target=out/f"b{batch}"/layout;target.mkdir(parents=True,exist_ok=False)
    execute(f"b{batch}-{layout}",[str(binary),"--outdir="+str(target/"m5out"),str(ROOT/"configs/gem5/motivation.py"),
       "--root-dir",str(ROOT),"--output-dir",str(target),"--task","growth","--model","llama2_7b",
       "--hardware",str(ROOT/cfg["hardware"]),"--source-run",state["sources"][str(batch)],
       "--batch-size",str(batch),"--layout",layout,"--contexts","128,129,130,131","--layers","all","--alignment-ms","100"])
    state["pairs"][str(batch)][layout]=str(target);save()
   execute(f"b{batch}-comparison",[PY,str(ROOT/"scripts/analyze_m3.py"),
      "--default",state["pairs"][str(batch)]["default"],"--balanced",state["pairs"][str(batch)]["balanced"],
      "--output-dir",str(out/f"b{batch}"/"comparison")])
  state["status"]="paired_simulations_completed";state["stage"]="completed";save()
 except Exception as exc:
  state.update(status="stopped",failure=str(exc));save();raise
 print("M3_LLAMA_STUDY",out)
if __name__=="__main__":main()
