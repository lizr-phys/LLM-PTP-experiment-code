#!/usr/bin/env python3
"""Select closed evidence and immutable source snapshots for the Windows handoff."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def pack(study,output):
    if not study.is_relative_to(ROOT/"results") or not output.is_relative_to(study):
        raise ValueError("Delivery must stay inside this study")
    output.mkdir()
    entries={}
    known={}
    def add(src,relative=None):
        src=Path(src)
        if not src.is_file() or src.is_symlink(): raise ValueError("Expected a regular evidence file: "+str(src))
        target=output/(relative or str(Path("evidence")/src.relative_to(ROOT)))
        if target.exists(): return
        target.parent.mkdir(parents=True,exist_ok=True)
        h=digest(src)
        if h in known: os.link(known[h],target)
        else:
            os.link(src,target)
            known[h]=target
        entries[str(target.relative_to(output))]=dict(sha256=h,bytes=src.stat().st_size,ubuntu_source=str(src))
    # The entry document is adapted only for its local image paths.
    text=(ROOT/"docs/reproduction-active-output-20261117.md").read_text()
    text=text.replace("../results/reproduction-active-output-20261117/figures/","figures/")
    (output/"README.md").write_text(text)
    entries["README.md"]=dict(sha256=digest(output/"README.md"),bytes=(output/"README.md").stat().st_size,
                              ubuntu_source=str(ROOT/"docs/reproduction-active-output-20261117.md"))
    known[entries["README.md"]["sha256"]]=output/"README.md"
    for folder in ("source-pinned-b8","source-fc-extension"):
        for p in sorted((study/folder).rglob("*")):
            if p.is_file(): add(p,Path("source")/p.relative_to(study))
    for p in sorted((study/"figures").iterdir()):
        if p.is_file(): add(p,Path("figures")/p.name)
    for pattern in ("*.json","*.csv","*.patch","*.txt","*.log","*.py","*.cpp","*.h"):
        for p in sorted(study.glob(pattern)): add(p)
    groups=("joint-prefix-full-s768-o16","joint-prefix-no-a-s768-o16",
            "joint-prefix-no-b-s768-o16","joint-prefix-no-c-s768-o16",
            "paise-auto-s512-o16","paise-auto-s768-o16","atu-forward-live-s768-o16",
            "system-fc-dla-b1-s512-o16","system-fc-ptp-b1-s512-o16",
            "c-fixed-live","c-remap-live-prefix","c-native-training",
            "fc-qualification","fc-qualification-b1")
    for name in groups:
        directory=study/name
        status=json.loads((directory/"execution.json").read_text())
        if status["exit_code"]!=0: raise ValueError("Evidence run did not pass: "+name)
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix in (".json",".csv",".npz",".npy",".log"): add(p)
    for parent in ("gpu-longer","gpu-b1-s512"):
        choices=list((study/parent).glob("*-gpu_only-*"))
        if len(choices)!=1: raise ValueError("GPU source is ambiguous")
        for p in sorted(choices[0].iterdir()):
            if p.is_file() and p.suffix in (".json",".csv",".npz",".log"): add(p)
    for folder in ("fig8-counterparts","forwarding","forwarding-b1-s512","forwarding-b1-s512-v2"):
        directory=study/folder
        if not directory.exists(): continue
        for p in sorted(directory.rglob("*")):
            if p.is_file() and p.suffix in (".json",".csv",".log",".txt"): add(p)
    # Figure-9 V counterpart uses the older common GPU trace and plan.
    older=ROOT/"results/ablation-paired-20261117"
    add(older/"base-plan.json")
    gpu=next((older/"gpu-trace").glob("*-gpu_only-*"))
    for p in sorted(gpu.iterdir()):
        if p.is_file() and p.suffix in (".json",".csv",".npz",".log"): add(p)
    add(ROOT/"reports/integration-current.json")
    integration=json.loads((ROOT/"reports/integration-current.json").read_text())
    for section in ("records","tensor_records"):
        for row in integration[section]:
            for p in sorted(Path(row["directory"]).rglob("*")):
                if p.is_file() and p.suffix in (".json",".csv",".log",".txt"): add(p)
    # Preserve the successful interface validation receipt; its large binaries stay on Ubuntu.
    matches=sorted((ROOT/"results").glob("integration-20261118T*"))
    for directory in matches:
        for p in directory.rglob("*"):
            if p.is_file() and p.suffix in (".json",".log",".txt"): add(p)
    for name in ("scripts/analyze_fc_system_baseline.py","scripts/pack_active_delivery.py",
                 "scripts/plot_active_native_ablation.py","scripts/plot_fc_system_baseline.py","tests/key_budget_probe.py",
                 "tests/active_output_bias_probe.py"):
        add(ROOT/name,Path("tools")/name)
    record=dict(scope="Selected simulation evidence; Ubuntu remains the source authority. Weights, environments and compiled simulators remain at their recorded Ubuntu paths.",
                files=entries,logical_bytes=sum(v["bytes"] for v in entries.values()),unique_content_bytes=sum(Path(v).stat().st_size for v in known.values()),
                file_count=len(entries))
    (output/"delivery-manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({k:record[k] for k in ("file_count","logical_bytes","unique_content_bytes")}))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    pack(a.study.resolve(),a.output.resolve())
if __name__=="__main__": main()
