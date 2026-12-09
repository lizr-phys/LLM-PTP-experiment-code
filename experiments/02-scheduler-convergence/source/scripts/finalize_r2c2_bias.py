#!/usr/bin/env python3
"""Complete analysis after the running collector finishes; no scheduled automation."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+"\n")
def main():
 p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args();out=Path(a.study).resolve()
 if not out.is_relative_to(ROOT/"results"):p.error("Invalid study path")
 begin=time.monotonic()
 while True:
  f=out/"study.json"
  study=json.loads(f.read_text()) if f.exists() else {}
  if study.get("ended_at"):
   if study.get("status")!="passed" or study.get("stage")!="all":raise RuntimeError("Collector incomplete; preserve evidence")
   break
  if time.monotonic()-begin>8*3600:raise RuntimeError("Collector wait exceeded eight hours")
  time.sleep(15)
 script=ROOT/"scripts/analyze_r2c2_bias.py"
 argv=[sys.executable,str(script),"--study",str(out)]
 receipt=dict(started_at=now(),argv=argv,cwd=str(ROOT),analysis_source_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
 with (out/"analysis-final.log").open("w") as log:
  result=subprocess.run(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
 receipt.update(exit_code=result.returncode,ended_at=now())
 dump(out/"analysis-execution.json",receipt)
 if result.returncode:raise RuntimeError("Final analysis failed; read analysis-final.log")
 print("ANALYSIS_COMPLETE",now(),flush=True)
if __name__=="__main__":main()
