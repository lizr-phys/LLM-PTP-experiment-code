"""Read complete steps from ongoing jobs and replay only the available prefix."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from evaluate import ARMS, Hardware, OPS, ROOT, SPECS, replay, rows_at


def complete_rows(f, layers):
    if not f.exists():
        return [],0
    with f.open(newline="") as stream:
        steps=defaultdict(list)
        for row in csv.DictReader(stream):
            if row and all(value not in ("",None) for value in row.values()):
                step=int(row["step"])
                steps[step].append({k:(v if k in ("operator","device") else int(v)) for k,v in row.items()})
    valid=[]
    expected={(layer,op) for layer in range(layers) for op in OPS}
    for step in range(len(steps)):
        rows=steps[step]
        if {(x["layer"],x["operator"]) for x in rows}!=expected or len(rows)!=len(expected):
            break
        valid.extend(rows)
    return valid,len(valid)//len(expected)


def inspect(folder, hw):
    config=json.loads((folder/"run-config.json").read_text())
    args=SimpleNamespace(**config)
    spec=SPECS[args.model]
    cal,cal_steps=complete_rows(folder/"calibration.csv",spec.layers)
    actual,completed=complete_rows(folder/"validation.csv",spec.layers)
    report=dict(workload=folder.name,model=args.model,layers=spec.layers,batch=args.batch,
                context=args.context,capacity=args.capacity,calibration_steps_complete=cal_steps,
                validation_steps_complete=completed,validation_steps_planned=args.steps,
                calibration_numerical_checks=len(cal),validation_numerical_checks=len(actual),
                full_validation_pass=(folder/"validation.json").is_file())
    if (folder/"calibration.json").is_file():
        meta=json.loads((folder/"calibration.json").read_text())
        assert meta["checks"]["pim"]==len(cal) and meta["status"]=="passed"
        report["calibration"]=meta
    if cal_steps and completed:
        report["prefix_scope"]="completed validation prefix with independent calibration seed"
        report["bias_arms"]={}
        for bias in (-.99,0.):
            listing={}
            for arm in ARMS:
                ans,_=replay(hw,args,actual,cal,completed,arm,bias,dict.fromkeys(OPS,0))
                listing[arm]=dict(device_ms=ans["total_ticks"]*1000/hw.tick_hz,
                                  forced_probes=ans.get("forced_probes",0),
                                  wrong=ans.get("wrong",0))
            report["bias_arms"][bias]=listing
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("runs",type=Path,nargs="+")
    args=cli.parse_args()
    hardware=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    with args.output.open("x") as file:
        json.dump([inspect(folder,hardware) for folder in args.runs],file,indent=2)
        file.write("\n")
