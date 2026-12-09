#!/usr/bin/env python3
"""Register a fresh reproduction directory while preserving every existing attempt."""
import argparse,csv,datetime as dt,hashlib,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open("rb") as f:
  for b in iter(lambda:f.read(2**20),b""):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--certify-completed-stages",action="store_true");a=p.parse_args()
 out=pathlib.Path(a.output).resolve()
 if a.certify_completed_stages:
  if not out.is_relative_to(ROOT/"results") or not out.is_dir():raise ValueError("existing project study required")
  names=set()
  for stage in ["core","diagnostic","control"]:
   status=json.loads((out/("collector-"+stage+".json")).read_text())
   if status["status"]!="passed" or status.get("failures"):raise ValueError("stage not complete: "+stage)
   names.update(x["name"] for x in status["done"])
  for name in names:
   cell=out/"cases"/name;rec=json.loads((cell/"execution.json").read_text())
   if rec.get("exit_code")!=0:raise ValueError("case not completed")
   for rel,h in rec["output_sha256"].items():
    if sha(cell/rel)!=h:raise ValueError("case evidence changed")
  certificate=out/"campaign.json"
  if certificate.exists():
   if json.loads(certificate.read_text())["status"]!="passed":raise ValueError("existing campaign not complete")
  else:certificate.write_text(json.dumps(dict(status="passed",completed_stages=["core","diagnostic","control"],verified_cases=len(names),certified_at=dt.datetime.now(dt.timezone.utc).isoformat()),indent=2)+"\n")
  print("COMPLETED_STAGES_CERTIFIED",len(names));return
 if not out.is_relative_to(ROOT/"results") or out.exists():raise ValueError("new project results directory required")
 plan=json.loads((ROOT/"configs/experiments/r2c2_epsilon_pilot_20261103.json").read_text())
 plan["registered_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
 refs=json.loads((ROOT/"results/r2c2-closedloop-v4-20261030/references.json").read_text())
 selection=[]
 for b,c in [(8,512),(4,512),(4,1024),(32,1024)]:
  path=pathlib.Path(refs[f"b{b}-c{c}-p1024"]);ref=json.loads(path.read_text())
  if ref["status"]!="passed":raise ValueError("reference not qualified")
  with (path.parent/"observations.csv").open() as f:rows=list(csv.DictReader(f))
  with (path.parent/"steps.csv").open() as f:steps=list(csv.DictReader(f))
  selection.append(dict(batch=b,context=c,reference=str(path),reference_sha256=sha(path),samples=ref["samples"],
   mean_pim=ref["means_ticks"],mean_step_ticks=sum(float(x["total_ticks"]) for x in steps)/ref["samples"],
   gpu={op:float(next(x["gpu_cost_ticks"] for x in rows if x["operator"]==op)) for op in ["AS","AV"]}))
 plan["selection"]=selection
 meta=json.loads((ROOT/"results/r2c2-closedloop-20261029/inputs/inputs.json").read_text())
 for x in meta:
  if sha(x["path"])!=x["sha256"]:raise ValueError("input changed")
 files=[x for sub in ["src/paise","src/pim","configs/hardware","configs/gem5","scripts","tests"] for x in (ROOT/sub).rglob("*") if x.is_file() and x.suffix in [".py",".cpp",".h",".cc",".hh",".json",".ini"]]
 guard={str(x.relative_to(ROOT)):sha(x) for x in sorted(files)}
 guard["vendor/gem5-pim/build/X86/gem5.opt"]=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
 out.mkdir();(out/"cases").mkdir()
 (out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
 env={**os.environ,"GIT_OPTIONAL_LOCKS":"0"}
 prov=dict(registered_utc=plan["registered_utc"],original_runtime_sha256=guard,inputs=meta,plan_sha256=sha(out/"plan.json"),
  git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,env=env,text=True).strip(),
  git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,env=env,text=True),python=sys.version,
  libraries={n:__import__(n).__version__ for n in ["numpy","scipy","matplotlib"]},
  boot_id=pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip())
 (out/"provenance-before.json").write_text(json.dumps(prov,indent=2)+"\n")
 print("REGISTERED",out)
if __name__=="__main__":main()
