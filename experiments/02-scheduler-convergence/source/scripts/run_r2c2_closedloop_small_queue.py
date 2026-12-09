#!/usr/bin/env python3
"""Run a disjoint far-tail small-batch queue; all scientific parameters stay frozen."""
import argparse,ast,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_r2c2_closedloop as base
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(11,23),required=True);a=p.parse_args()
out=ROOT/"results/r2c2-closedloop-v2-20261029";inputs=ROOT/"results/r2c2-closedloop-20261029/inputs"
os.environ["PAISE_DLA_PROFILE_CACHE"]=str(ROOT/"results/r2c2-closedloop-cache-validation-20261029/profiles")
plan=json.loads((out/"plan.json").read_text())
node=next(n for n in ast.walk(ast.parse((ROOT/"scripts/run_r2c2_closedloop.py").read_text()))
          if isinstance(n,ast.FunctionDef) and n.name=="execute")
source=ast.unparse(node).replace("configs/gem5/r2c2_closedloop.py","configs/gem5/r2c2_closedloop_cached.py")
namespace=dict(vars(base),out=out,inputs=inputs);exec(compile(source,"<frozen-small-queue-execute>","exec"),namespace)
cases=[c for c in plan["cases"] if c["tag"]=="core" and c["batch"]==2 and c["seed"]==a.seed]
record=dict(at=base.stamp(),seed=a.seed,driver_sha256=base.sha(Path(__file__)),plan_sha256=base.sha(out/"plan.json"),
            scientific_parameters_changed=False,finished=[],failures=[],max_total_small_batch_simulators=4)
for cfg in reversed(cases):
    cell=out/"cases"/cfg["name"]
    if (cell/"execution.json").exists():continue
    # Stop rather than contend with the primary collector if its forward queue arrives.
    main_state=json.loads((out/"study.json").read_text())
    forward=[n for n in main_state["finished"] if f"core-b2-c128-s{a.seed}-" in n]
    if forward:break
    if base.avail()<2*1024**3:break
    ref=Path(json.loads((out/"references.json").read_text())["b2-c128-p128"])
    try:
        r=namespace["execute"]("cases/"+cfg["name"],cfg,ref)
        if r["status"]!="passed":raise RuntimeError(r["status"])
        path=cell/"execution.json";receipt=json.loads(path.read_text())
        receipt["dla_cache_audit_sha256"]=base.sha(cell/"m5out/dla-cache-audit.json")
        receipt["environment"]=dict(PAISE_DLA_PROFILE_CACHE=os.environ["PAISE_DLA_PROFILE_CACHE"])
        base.dump(path,receipt);record["finished"].append(cfg["name"])
    except Exception as error:record["failures"].append(dict(case=cfg["name"],error=str(error)))
    base.dump(out/f"extra-core-queue-seed{a.seed}.json",record)
record["ended_at"]=base.stamp();base.dump(out/f"extra-core-queue-seed{a.seed}.json",record)
