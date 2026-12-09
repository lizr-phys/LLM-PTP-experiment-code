#!/usr/bin/env python3
"""Only the authorized GPT2 M3 layout x batch pairs; no M2 or scheduler study."""
import argparse,datetime,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import dump_json,read_json,sha
PY="/home/lizr/software/venvs/research-base/bin/python"
CORE=["model.py","experiment.py","layout.py","dla_trace.py","backend.py",
      "attention_capture.py","statistics.py","pretrained.py"]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output-dir",default="results/m3-layout-b2-20261023")
 p.add_argument("--run-timeout",type=int,default=1800)
 a=p.parse_args()
 if sys.platform!="linux":p.error("Run on Ubuntu")
 out=(ROOT/a.output_dir).resolve()
 if not out.is_relative_to(ROOT):p.error("Stay within PAISE")
 out.mkdir(parents=True,exist_ok=False)
 cfg=read_json(ROOT/"configs/experiments/m3_layout_batches_20261023.json")
 state=dict(status="running",config=cfg,jobs=[],sources={},pairs={},
    llm_ptp_status="waiting_for_user_mapping_rules",
    human_scope="User confirmed PAISE and original diagnostic reference only; LLM-PTP deferred",
    started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
 def save():dump_json(out/"study.json",state)
 save()
 def execute(label,argv,logged=False):
  if logged:argv=[PY,str(ROOT/"scripts/run_logged.py"),"--label","m3pair-"+label,
      "--timeout",str(a.run_timeout),"--seed","7","--config",
      str(ROOT/"configs/experiments/m3_layout_batches_20261023.json"),"--",*argv]
  log=out/(label+".log")
  item=dict(label=label,argv=argv,log=str(log),status="running")
  state["jobs"].append(item);save();start=time.monotonic()
  try:
   with log.open("w") as f:
    job=subprocess.run(argv,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
        env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
   item.update(exit_code=job.returncode,status="passed" if job.returncode==0 else "failed")
  finally:item["wall_seconds"]=time.monotonic()-start;save()
  if job.returncode:raise RuntimeError("Failed "+label+"; "+str(log))
  print("M3_PAIR_DONE",label,"wall",round(item["wall_seconds"],2),flush=True)
  return log.read_text()
 try:
  b1=ROOT/cfg["source_b1"]
  versions=read_json(b1/"versions.json")
  reuse={str(Path("src/paise")/n):versions["inputs"].get(str(Path("src/paise")/n))==sha(ROOT/"src/paise"/n) for n in CORE}
  if not all(reuse.values()):raise ValueError("B1 model/capture/timing source differs")
  dump_json(out/"b1-source-reuse.json",dict(source=str(b1),core_hashes_match=reuse,
      hardware_match=read_json(b1/"result.json")["hardware"]==read_json(ROOT/cfg["hardware"]),
      note="Reuse source operands only; rerun both B1 M3 layouts with identical instrumented worker"))
  state["sources"]["1"]=str(b1);save()
  execute("source-b2",[PY,str(ROOT/"scripts/run_m1.py"),"--model","gpt2_small",
      "--input-length","512","--output-length","4","--batch-size","2","--seed","7",
      "--hardware",cfg["hardware"],"--mode","paise","--offload-policy","as_av",
      "--pim-kv-capacity","1024","--weights-dir",cfg["weights_dir"],
      "--capture-contexts",",".join(map(str,cfg["contexts"])),
      "--output-dir",str(out/"source-b2"),"--formal","--allow-long","--timeout",str(a.run_timeout)])
  text=(out/"source-b2.log").read_text()
  b2=Path(re.search(r"M1_OUTPUT_DIRECTORY=(.+)",text).group(1).strip())
  state["sources"]["2"]=str(b2);save()
  execute("source-b2-reference",[PY,str(ROOT/"tests/replay_pim_fp16.py"),
      "--pim-run",str(b2),"--output-dir",str(out/"source-b2-fp16-reference")],logged=True)
  input_proof={}
  for batch,source in [(1,b1),(2,b2)]:
   r=read_json(source/"result.json")
   if (r["batch"],r["input_length"],r["output_length"],r["pim_kv_capacity"])!=(batch,512,4,1024):
    raise ValueError("Source conditions differ")
   with np.load(source/"numerical.npz",allow_pickle=False) as d:
    prompt=d["prompt"]
    input_proof[str(batch)]=dict(shape=list(prompt.shape),row_sha256=[
       hashlib.sha256(row.tobytes()).hexdigest() for row in prompt],
       nonzero_k_by_request=[int(np.count_nonzero(d["k"][:,b])) for b in range(batch)],
       nonzero_v_by_request=[int(np.count_nonzero(d["v"][:,b])) for b in range(batch)])
    if batch==1:first=prompt[0].copy()
    else:
     if not np.array_equal(first,prompt[0]) or np.array_equal(prompt[0],prompt[1]):
      raise ValueError("Batch prompts do not share first request / distinct second request")
  dump_json(out/"batch-input-proof.json",input_proof)
  binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
  for batch in cfg["batches"]:
   state["pairs"][str(batch)]={}
   for layout in cfg["layouts"]:
    target=out/f"b{batch}"/layout;target.mkdir(parents=True,exist_ok=False)
    execute(f"b{batch}-{layout}",[str(binary),"--outdir="+str(target/"m5out"),
       str(ROOT/"configs/gem5/motivation.py"),"--root-dir",str(ROOT),
       "--output-dir",str(target),"--task","growth","--model","gpt2_small",
       "--hardware",str(ROOT/cfg["hardware"]),"--source-run",state["sources"][str(batch)],
       "--batch-size",str(batch),"--layout",layout,
       "--contexts",",".join(map(str,cfg["contexts"])),"--layers","all"],logged=True)
    state["pairs"][str(batch)][layout]=str(target);save()
   execute(f"b{batch}-comparison",[PY,str(ROOT/"scripts/analyze_m3.py"),
     "--default",state["pairs"][str(batch)]["default"],"--balanced",state["pairs"][str(batch)]["balanced"],
     "--output-dir",str(out/f"b{batch}"/"comparison")],logged=True)
  state["status"]="paired_simulations_completed";save()
 except Exception as exc:
  state.update(status="stopped",failure=str(exc));save();raise
 print("M3_PAIR_STUDY",out)
if __name__=="__main__":main()
