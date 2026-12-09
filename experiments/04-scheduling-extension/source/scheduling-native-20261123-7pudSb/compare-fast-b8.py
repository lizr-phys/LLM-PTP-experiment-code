"""Gate full optimized Llama execution on exact B8 device-ledger checks."""
import csv
import json
from pathlib import Path
from dataclasses import replace
from runpy import run_path
import sys
from time import process_time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(BASE))
fast=run_path(str(HERE/"compare-fast-host.py"))
library=fast["NEW"]


def compare_wide(output):
    api=run_path(str(BASE/"native-profile.py"))
    profile=api["sample"]
    profile.__globals__["LIBRARY"]=library
    spec=replace(api["SPECS"]["llama2_7b"],layers=1)
    engine=api["Hardware"](api["HARDWARE"])
    ref=BASE/"native-llama-holdout/b8-c1024-k2048"
    archived=json.loads((ref/"summary.json").read_text())
    start=process_time()
    profile(engine,spec,api["load_atu"](),(8,1024,2048),archived["samples"],archived["seed"],output)
    new=json.loads((output/"summary.json").read_text())
    if {k:v for k,v in new.items() if k!="wall_seconds"}!={
            k:v for k,v in archived.items() if k!="wall_seconds"}:
        raise ValueError("The wide-layout summary changed")
    with (ref/"native.csv").open(newline="") as f:
        old_rows=list(csv.DictReader(f))
    with (output/"native.csv").open(newline="") as f:
        new_rows=list(csv.DictReader(f))
    if new_rows!=old_rows:
        raise ValueError("The wide-layout per-operator receipt changed")
    return dict(layout=2048,native_sample_rows=len(new_rows),match_exact=True,
                input_seed=archived["seed"],cpu_seconds=process_time()-start)


def main():
    a=json.loads((HERE/"fast-host-small/result.json").read_text())
    b=json.loads((HERE/"fast-host-large/result.json").read_text())
    if a["status"]!="passed" or b["status"]!="passed":
        raise ValueError("Missing optimization validation")
    output=HERE/"fast-host-b8-cross"
    output.mkdir()
    api=run_path(str(BASE/"frozen-kv.py"))
    ref=json.loads((HERE/"llama-prefix-holdout-k1280.json").read_text())
    frozen=fast["frozen_trial"](api,library,("llama2_7b",8,1024,1280),[1,32],88287,ref)
    standard=compare_wide(output/"wide-original")
    val=dict(status="passed",scope="Raw baseline moving-KV and candidate frozen-layout timing match exactly on B8 C1024",
             frozen_capacity=1280,frozen_candidate=frozen,original_mirror=standard)
    fast["write_result"](output/"result.json",val)


if __name__=="__main__":
    main()

