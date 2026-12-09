"""Check that the host optimization preserves PIM receipts and measure CPU time."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from runpy import run_path
import sys
from time import monotonic,process_time

HERE=Path(__file__).resolve().parent
KNOWN=HERE.parent/"scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(KNOWN))
PARENT=Path("/home/lizr/projects/PAISE")
OLD=PARENT/"build/active-remap/libpaise_study.so"
NEW=HERE/"fast-host-build/libpaise_study.so"


def json_file(path):
    return json.loads(path.read_text())


def frozen_trial(api,library,shape,tails,seed,reference):
    api["full"].LIBRARY=library
    start,cpu=monotonic(),process_time()
    data=api["run"](*shape,tails,seed)
    elapsed=monotonic()-start
    charged=process_time()-cpu
    if data!=reference:
        raise ValueError(f"Different numerical checks or simulated receipts: {shape}, {library}")
    return dict(library=str(library),cpu_seconds=charged,wall_seconds=elapsed,
                recorded_checks=data["pim_checks"],match_all_receipt_fields=True)


def mirror_trial(output):
    api=run_path(str(KNOWN/"native-profile.py"))
    api["sample"].__globals__["LIBRARY"]=NEW
    spec=replace(api["SPECS"]["llama2_7b"],layers=1)
    hw=api["Hardware"](api["HARDWARE"])
    atu=api["load_atu"]()
    case=output/"llama-mirror-b2-c256"
    started=process_time()
    api["sample"](hw,spec,atu,(2,256,512),2,88293,case)
    cpu=process_time()-started
    expected=HERE/"routine-llama-test/b2-c256-k512"
    new=json_file(case/"summary.json")
    ref=json_file(expected/"summary.json")
    expected_summary={k:v for k,v in ref.items() if k!="wall_seconds"}
    got_summary={k:v for k,v in new.items() if k!="wall_seconds"}
    if expected_summary!=got_summary:
        raise ValueError("The normal AS/AV-with-moving-KV summary changed")
    with (case/"native.csv").open(newline="") as f:
        first=list(csv.DictReader(f))
    with (expected/"native.csv").open(newline="") as f:
        second=list(csv.DictReader(f))
    if first!=second or not first:
        raise ValueError("The normal AS/AV-with-moving-KV device ledger changed")
    return dict(cpu_seconds=cpu,checked_native_rows=len(first),exact_per_row_device_ledger=True)


def timer_fields(path):
    ratios={}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        label,value=line.strip().split(":",1)
        if label in ("User time (seconds)","System time (seconds)"):
            ratios[label]=float(value)
    if len(ratios)!=2:
        raise ValueError("Missing archived host performance fields")
    return sum(ratios.values())


def write_result(path, report):
    with path.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(json.dumps(report,indent=2),flush=True)


def main(phase,output):
    output.mkdir()
    api=run_path(str(KNOWN/"frozen-kv.py"))
    if phase=="small":
        archived=json_file(HERE/"host-pim-original.json")["receipt"]
        shape=("llama2_7b",1,128,256)
        records=[frozen_trial(api,lib,shape,[1,8,16],46302,archived) for lib in (OLD,NEW,NEW,OLD)]
        ratio=sum(r["cpu_seconds"] for r in records if r["library"]==str(OLD))/sum(
                  r["cpu_seconds"] for r in records if r["library"]==str(NEW))
        report=dict(status="passed",scope="Four counterbalanced host runs; cycles and archived numerical checks exact",
                    cases=records,small_cpu_speedup=ratio,ordinary_mirror=mirror_trial(output))
    else:
        archived=json_file(HERE/"llama-prefix-holdout-k1024.json")
        trial=frozen_trial(api,NEW,("llama2_7b",8,1024,1024),[1,32],88287,archived)
        old_cpu=timer_fields(HERE/"llama-prefix-holdout-k1024.resources.txt")
        report=dict(status="passed",scope="Matched B8/C1024 native frozen layout and independent input",
                    candidate=trial,archived_host_cpu_seconds=old_cpu,
                    retrospective_cpu_speedup=old_cpu/trial["cpu_seconds"])
    write_result(output/"result.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("small","large"))
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    main(args.phase,args.output)

