#!/usr/bin/env python3
"""Verify the shared GPU prefix and freeze the previous C layout for a longer pair."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from run_active_paise import ROOT,read_json,sha,write_json
from run_paired_atu_profiles import layouts_for
from paise.c_online_layout import balance_observed_channels
from paise.hardware import Hardware

STUDY=ROOT/"results/reproduction-active-output-20261117"
PYTHON=Path(sys.executable)
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))
def run(command,log):
    with log.open("x") as f:
        proc=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),
                            stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode: raise RuntimeError("Failed child; see "+str(log))
def main():
    begin=time.monotonic()
    while True:
        choices=list((STUDY/"gpu-c-tail-s512").glob("*-gpu_only-*"))
        if len(choices)==1 and (choices[0]/"execution.json").is_file():
            source=choices[0]
            if read_json(source/"execution.json")["exit_code"]: raise RuntimeError("GPU source failed")
            break
        if time.monotonic()-begin>7200: raise TimeoutError("Waiting for the authorized GPU run")
        time.sleep(5)
    old=next((ROOT/"results/ablation-paired-20261117/gpu-trace").glob("*-gpu_only-*"))
    count=32
    limit=512+count-1
    checked=[]
    with np.load(old/"numerical.npz",allow_pickle=False) as a,np.load(source/"numerical.npz",allow_pickle=False) as b:
        for key in ("prompt","tokens","logits","hidden","k","v"):
            u,v=a[key],b[key]
            if key in ("tokens","logits","hidden"): u,v=u[:count],v[:count]
            elif key in ("k","v"): u,v=u[...,:limit,:],v[...,:limit,:]
            if u.shape!=v.shape or u.tobytes()!=v.tobytes(): raise ValueError("GPU prefix differs at "+key)
            checked.append(key)
    at=rows(old/"tokens.csv")[:count]
    bt=rows(source/"tokens.csv")[:count]
    if any(u["duration_ticks"]!=v["duration_ticks"] for u,v in zip(at,bt,strict=True)):
        raise ValueError("Common GPU prefix timing changed")
    common=dict(source=str(source),old_source=str(old),equal_gpu_steps=count,arrays_bitwise=checked,
                gpu_token_durations_identical=True,source_execution_sha256=sha(source/"execution.json"))
    write_json(STUDY/"c-tail-common-prefix.json",common)
    print("GPU_PREFIX_VERIFIED",count,flush=True)
    plan=STUDY/"c-tail-plan.json"
    training=STUDY/"c-tail-training"
    worker=ROOT/"scripts/run_online_remap_counterpart.py"
    prefix=[str(PYTHON),"-u","-B",str(worker),"--source",str(source),"--plan",str(plan)]
    run(prefix+["--steps","4","--variant","fixed","--output",str(training)],STUDY/"c-tail-training.log")
    a=np.load(STUDY/"c-native-training/foreground-banks.npy",allow_pickle=False)
    b=np.load(training/"foreground-banks.npy",allow_pickle=False)
    if a.shape!=b.shape or a.tobytes()!=b.tobytes(): raise ValueError("Warmup bank requests changed")
    hw=Hardware(ROOT/read_json(plan)["hardware"])
    layout=layouts_for(read_json(source/"result.json"),read_json(plan),hw)["v"]
    swaps,_=balance_observed_channels(layout,2,3,b[1:])
    expected=read_json(STUDY/"c-remap-live-prefix/frozen-layout.json")["swaps"]
    if json.loads(json.dumps(swaps))!=expected: raise ValueError("Existing frozen layout differs")
    write_json(STUDY/"c-tail-frozen-check.json",dict(warmup_bank_requests_identical=True,
       swaps_identical_to_32_steps=True,swaps=expected,layout_reference_sha256=sha(STUDY/"c-remap-live-prefix/frozen-layout.json")))
    print("C_LAYOUT_FROZEN",len(swaps),flush=True)
    children=[]
    for variant in ("fixed","remap"):
        out=STUDY/("c-tail-"+variant)
        command=prefix+["--steps","128","--variant",variant,"--output",str(out)]
        if variant=="remap": command+=["--training",str(training),"--copy-policy","live-prefix"]
        log=(STUDY/("c-tail-"+variant+".log")).open("x")
        proc=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),stdout=log,stderr=subprocess.STDOUT)
        log.close()
        children.append((variant,proc,command))
    write_json(STUDY/"c-tail-launch.json",dict(source=str(source),children=[dict(variant=k,pid=p.pid,argv=c) for k,p,c in children]))
    codes={k:p.wait() for k,p,_ in children}
    write_json(STUDY/"c-tail-child-exits.json",codes)
    if any(codes.values()): raise RuntimeError("A paired C child failed")
    run([str(PYTHON),"-B",str(ROOT/"scripts/analyze_online_remap_counterpart.py"),
         "--fixed",str(STUDY/"c-tail-fixed"),"--remap",str(STUDY/"c-tail-remap"),
         "--output",str(STUDY/"verified-c-tail128.json")],STUDY/"c-tail-analysis.log")
    actual=read_json(STUDY/"c-tail-remap/frozen-layout.json")["swaps"]
    if actual!=expected: raise ValueError("The executed layout differs")
    print("C_TAIL_PAIR_VERIFIED",flush=True)
if __name__=="__main__": main()
