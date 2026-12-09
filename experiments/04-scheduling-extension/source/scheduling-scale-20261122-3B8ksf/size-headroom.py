"""Summarize size-dependent headroom with the simulator's actual profile files."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, read_profiles


def gem5_metrics(root, hw):
    for path in sorted(root.glob("*-screen/*/profile.json")):
        data=json.loads(path.read_text())
        if data["status"]!="passed" or data["layers"]!=1:
            raise ValueError(f"Unqualified scale profile {path}")
        with path.with_name("profile.csv").open(newline="") as f:
            records=list(csv.DictReader(f))
        if int(data["steps"])*2!=len(records) or sum(int(row["actual_ticks"])+int(row["common_ticks"])
                                                       for row in records)!=data["device_ticks"]:
            raise ValueError(f"Wrong case coverage or accounting in {path}")
        spec=SPECS[data["model"]]
        byop={op:[r for r in records if r["operator"]==op] for op in NAMES}
        gpu=sum(median(int(r["gpu_ticks"]) for r in byop[op]) for op in NAMES)
        canonical=median(int(r["kv_kv_update"]) for r in byop["AS"])
        common=gpu_common(hw,spec,data["batch"],data["context"],canonical)
        fit=sum(median(min(int(r["actual_ticks"]),int(r["gpu_ticks"])) for r in byop[op]) for op in NAMES)
        original=common+gpu*spec.layers
        yield dict(source="gem5",model=spec.name,batch=data["batch"],context=data["context"],
                   capacity=data["capacity"],all_gpu_full_ms=original/hw.tick_hz*1000,
                   gpu_as_av_share=gpu*spec.layers/original,
                   zero_attention_max_speedup=original/common,
                   same_capacity_per_task_bound=original/(common+fit*spec.layers))


def native_metrics(root, hw):
    for parent in sorted(root.glob("native-*")):
        if not parent.is_dir():
            continue
        for (model,batch,context),tiers in read_profiles(parent).items():
            spec=SPECS[model]
            for cap,data in tiers.items():
                gpu=sum(data[op].gpu for op in NAMES)
                common=gpu_common(hw,spec,batch,context,data["canonical_kv_ticks"])
                fit=sum(min(data[op].pim+data[op].mirror,data[op].gpu) for op in NAMES)
                original=common+gpu*spec.layers
                yield dict(source=parent.name,model=spec.name,batch=batch,context=context,capacity=cap,
                           all_gpu_full_ms=original/hw.tick_hz*1000,gpu_as_av_share=gpu*spec.layers/original,
                           zero_attention_max_speedup=original/common,
                           same_capacity_per_task_bound=original/(common+fit*spec.layers))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    hw=Hardware(HARDWARE)
    rows=[*gem5_metrics(args.study,hw),*native_metrics(args.study,hw)]
    with args.output.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows of measured PIM paths and modeled all-decoder GPU work")


if __name__=="__main__":
    main()
