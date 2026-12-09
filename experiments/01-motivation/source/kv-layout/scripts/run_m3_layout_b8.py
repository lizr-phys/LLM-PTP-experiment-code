#!/usr/bin/env python3
"""Append only GPT2 M3 B8; reuse verified B1/B2 without rerunning them."""
import argparse,datetime,hashlib,os,re,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import read_json,dump_json,sha
from paise.layout import Layout,ColumnSequentialLayout
PY="/home/lizr/software/venvs/research-base/bin/python"
CORE=["model.py","experiment.py","layout.py","dla_trace.py","backend.py",
      "attention_capture.py","statistics.py","pretrained.py"]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output-dir",default="results/m3-layout-b8-20261024")
 p.add_argument("--run-timeout",type=int,default=10800)
 a=p.parse_args()
 if sys.platform!="linux":p.error("Run on Ubuntu")
 out=(ROOT/a.output_dir).resolve()
 if not out.is_relative_to(ROOT):p.error("Stay inside PAISE")
 cfgpath=ROOT/"configs/experiments/m3_layout_b8_20261024.json"
 cfg=read_json(cfgpath)
 out.mkdir(parents=True,exist_ok=False)
 state=dict(status="running",config=cfg,jobs=[],sources={},pairs={},
    reused_batches=[1,2,4],executed_batches=[8],
    llm_ptp_status="waiting_for_user_mapping_rules",
    human_scope="User requested B8 of the same executable M3 pair; no M2 or new layout",
    started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
 def save():dump_json(out/"study.json",state)
 def execute(label,argv,logged=False):
  if logged:argv=[PY,str(ROOT/"scripts/run_logged.py"),"--label","m3b8-"+label,
      "--timeout",str(a.run_timeout),"--seed","7","--config",str(cfgpath),"--",*argv]
  log=out/(label+".log")
  item=dict(label=label,argv=argv,log=str(log),status="running")
  state["jobs"].append(item);save();start=time.monotonic()
  with log.open("w") as f:
   q=subprocess.run(argv,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
       env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
  item.update(exit_code=q.returncode,status="passed" if q.returncode==0 else "failed",
      wall_seconds=time.monotonic()-start);save()
  if q.returncode:raise RuntimeError("Failed "+label+"; see "+str(log))
  print("M3_B8_DONE",label,"wall",round(item["wall_seconds"],2),flush=True)
  return log.read_text()
 save()
 try:
  old=ROOT/cfg["reuse_study"];prev=read_json(old/"study.json")
  if prev["status"]!="paired_simulations_completed":raise ValueError("Old pairs incomplete")
  hardware=read_json(ROOT/cfg["hardware"])
  b1=Path(prev["sources"]["1"]);versions=read_json(b1/"versions.json")
  core={str(Path("src/paise")/n):versions["inputs"].get(str(Path("src/paise")/n))==sha(ROOT/"src/paise"/n) for n in CORE}
  if not all(core.values()):raise ValueError("B1 capture/model/timing has changed")
  binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
  if versions["gem5_sha256"]!=sha(binary):raise ValueError("Simulator binary has changed")
  wanted=["src/paise/"+n for n in CORE]+["src/paise/motivation_worker.py",
      "src/paise/layout_diagnostic.py","configs/gem5/motivation.py","src/pim/tensor_backend.cpp",
      "src/pim/tensor_backend.h",cfg["hardware"]]
  reuse=[]
  for batch in [1,2,4]:
   source=Path(prev["sources"][str(batch)])
   sr=read_json(source/"result.json")
   if (sr["batch"],sr["input_length"],sr["output_length"],sr["pim_kv_capacity"],sr["seed"])!=(batch,512,4,1024,7):
    raise ValueError("Old source conditions differ")
   state["sources"][str(batch)]=str(source);state["pairs"][str(batch)]=prev["pairs"][str(batch)]
   for layout,path in state["pairs"][str(batch)].items():
    path=Path(path);result=read_json(path/"result.json")
    job=next((j for j in prev["jobs"] if j["label"]==f"b{batch}-{layout}"),None)
    if job is not None:
     raw=Path(re.search(r"RUN_DIRECTORY=(.+)",Path(job["log"]).read_text()).group(1).strip())
    else:
     prior=read_json(old/"reuse-evidence.json")["groups"]
     raw=Path(next(j["raw_log"] for j in prior if j["batch"]==batch and j["layout"]==layout))
    meta=read_json(raw/"metadata.json")
    matches={n:meta["project_input_sha256"].get(n)==sha(ROOT/n) for n in wanted}
    if not all(matches.values()) or meta["exit_code"]!=0:raise ValueError("Old replay implementation differs")
    if not (result["status"]=="passed" and result["independent_fp16_bitwise_passed"]
            and result["all_requests_nonzero_and_updated"] and result["hardware"]==hardware
            and result["batch"]==batch and result["contexts"]==cfg["contexts"]
            and result["sampled_layers"]==list(range(12))):
     raise ValueError("Old pair invalid or conditions differ")
    reuse.append(dict(batch=batch,layout=layout,path=str(path),raw_log=str(raw),
       result_sha256=sha(path/"result.json"),checkpoints_sha256=sha(path/"checkpoints.csv"),
       numerical_sha256=sha(path/"numerical.npz"),implementation_matches=matches,exit_code=0))
  dump_json(out/"reuse-evidence.json",dict(source_study=str(old),source_core_matches=core,groups=reuse))
  kk=Layout(96,1024,64,64,4);vv=ColumnSequentialLayout(96,64,1024,64,1)
  rows=12*(kk.span_rows+vv.span_rows)
  if rows>hardware["pim"]["data_rows"]:raise ValueError("B8 exceeds PIM address rows")
  dump_json(out/"resource-plan.json",dict(batch=8,heads_per_request=12,matrices=96,layers=12,
      k_image_shape=list(kk.image.shape),v_image_shape=list(vv.image.shape),
      physical_image_bytes_all_layers=12*(kk.physical_bytes+vv.physical_bytes),
      pim_rows_required=rows,pim_rows_available=hardware["pim"]["data_rows"],
      meminfo=Path("/proc/meminfo").read_text(),disk_free_bytes=__import__("shutil").disk_usage(ROOT).free,
      note="PIM address reservation is not host RSS; no PIM rows or environment changed"))
  del kk,vv
  save()
  execute("source-b8",[PY,str(ROOT/"scripts/run_m1.py"),"--model","gpt2_small",
      "--input-length","512","--output-length","4","--batch-size","8","--seed","7",
      "--hardware",cfg["hardware"],"--mode","paise","--offload-policy","as_av",
      "--pim-kv-capacity","1024","--weights-dir",cfg["weights_dir"],
      "--capture-contexts",",".join(map(str,cfg["contexts"])),"--output-dir",str(out/"source-b8"),
      "--formal","--allow-long","--timeout",str(a.run_timeout)])
  source=Path(re.search(r"M1_OUTPUT_DIRECTORY=(.+)",(out/"source-b8.log").read_text()).group(1).strip())
  sr=read_json(source/"result.json")
  if (sr["batch"],sr["input_length"],sr["output_length"],sr["pim_kv_capacity"],sr["seed"])!=(8,512,4,1024,7):
   raise ValueError("B8 source conditions differ")
  state["sources"]["8"]=str(source);save()
  execute("source-b8-reference",[PY,str(ROOT/"tests/replay_pim_fp16.py"),
      "--pim-run",str(source),"--output-dir",str(out/"source-b8-fp16-reference")],logged=True)
  oracle=read_json(out/"source-b8-fp16-reference/diagnosis.json")
  if not (oracle["status"]=="matched" and all(oracle["cache_equal"].values()) and
       all(z[k] for z in oracle["checks"] for k in ["logits_bitwise_equal","hidden_bitwise_equal","tokens_equal"])):
   raise ValueError("B8 independent FP16 reference failed")
  with np.load(b1/"numerical.npz",allow_pickle=False) as x:first=x["prompt"][0].copy()
  with np.load(source/"numerical.npz",allow_pickle=False) as x:
   prompt=x["prompt"];hashes=[hashlib.sha256(row.tobytes()).hexdigest() for row in prompt]
   proof=dict(shape=list(prompt.shape),row_sha256=hashes,
       first_prompt_equals_B1=bool(np.array_equal(first,prompt[0])),
       all_eight_prompts_distinct=len(set(hashes))==8,
       nonzero_k_by_request=[int(np.count_nonzero(x["k"][:,b])) for b in range(8)],
       nonzero_v_by_request=[int(np.count_nonzero(x["v"][:,b])) for b in range(8)])
  if not (proof["first_prompt_equals_B1"] and proof["all_eight_prompts_distinct"]
      and all(proof["nonzero_k_by_request"]) and all(proof["nonzero_v_by_request"])):
   raise ValueError("B8 request/input proof failed")
  dump_json(out/"batch-input-proof.json",proof)
  state["pairs"]["8"]={};save()
  for layout in cfg["layouts"]:
   target=out/"b8"/layout;target.mkdir(parents=True,exist_ok=False)
   execute("b8-"+layout,[str(binary),"--outdir="+str(target/"m5out"),
       str(ROOT/"configs/gem5/motivation.py"),"--root-dir",str(ROOT),"--output-dir",str(target),
       "--task","growth","--model","gpt2_small","--hardware",str(ROOT/cfg["hardware"]),
       "--source-run",str(source),"--batch-size","8","--layout",layout,
       "--contexts",",".join(map(str,cfg["contexts"])),"--layers","all"],logged=True)
   state["pairs"]["8"][layout]=str(target);save()
  execute("b8-comparison",[PY,str(ROOT/"scripts/analyze_m3.py"),
      "--default",state["pairs"]["8"]["default"],"--balanced",state["pairs"]["8"]["balanced"],
      "--output-dir",str(out/"b8"/"comparison")],logged=True)
  state["status"]="paired_simulations_completed";save()
 except Exception as exc:
  state.update(status="stopped",failure=str(exc));save();raise
 print("M3_B8_STUDY",out)
if __name__=="__main__":main()
