"""Attach block-measured runtime control to the matched short-route device ledger."""
import json
from pathlib import Path
from runpy import run_path

here=Path(__file__).resolve().parent
m=run_path(str(here/"evaluate-guarded-menu.py"))
from guarded_dispatch import LEGACY, dispatch, evaluate_menu, lookup_p95_ns

raw=json.loads((here/"short-route-audit.json").read_text())
baseline=json.loads((here/"llama-smoke-balanced-audit.json").read_text())
if ((here/"short-route.retry.exit").read_text().strip()!="0" or raw["status"]!="passed" or
        raw["baseline_device_ms"]!=baseline["baseline_device_ms"] or
        raw["completed_tasks"]!=baseline["tasks"] or raw["argmax_same"]!=raw["completed_tasks"]):
    raise ValueError("The short-route experiment did not complete the matched device workload")
planner=m["load_planner"]()
hw=m["Hardware"](m["HARDWARE"])
hw.dla_model=None
shape=(raw["model"],raw["batch"],raw["context"])
prior=next(train for key,train,_ in m["gather"]("llama") if key==shape)
short,_,_,_=evaluate_menu(planner,hw,shape,prior,raw["steps"])
if short==LEGACY or short.__dict__!=raw["device_route"]:
    raise ValueError("The finalized compiler differs from the actual short route")
ns=lookup_p95_ns({(shape,raw["steps"]):short},shape,raw["steps"],short)
new=raw["guarded_device_ms"]+ns/1e6
filtered={k:v for k,v in raw.items() if k not in (
    "lookup_cpu_median_ns","advantage_with_candidate_lookup","guarded_with_lookup_ms")}
filtered.update(control_p95_ns=ns,raw_single_lookup_timer_median_ns=raw["lookup_cpu_median_ns"],
                guarded_total_ms=new,speedup=raw["baseline_device_ms"]/new,
                relative_latency_reduction=1-new/raw["baseline_device_ms"],
                control_scope="1024-request blocks, p95 per request including measured loop cost")
with (here/"short-route-balanced.json").open("x") as out:
    json.dump(filtered,out,indent=2)
    out.write("\n")
print(json.dumps(filtered,indent=2))

