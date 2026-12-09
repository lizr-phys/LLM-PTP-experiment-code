#!/usr/bin/env python3
"""Paper-method entry: Fig15 GPU-only, AS-only, AS+AV or existing cost scheduler.

Explicit AS arms reproduce experimental placement choices, not calibrated
Algorithm1 decisions. All PIM data and timing still use the real backend.
"""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_m1 import main as run

def main():
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument("--variant",choices=["gpu_only","as_only","as_av","auto"],default="as_av")
    a,remaining=p.parse_known_args()
    if any(x=="--mode" or x.startswith("--mode=") or x=="--offload-policy" or
           x.startswith("--offload-policy=") for x in remaining):
        p.error("Use --variant to select the paper experiment arm")
    mode="gpu_only" if a.variant=="gpu_only" else "paise"
    policy=a.variant if a.variant in ["as_only","as_av"] else "auto"
    if not any(x=="--output-dir" or x.startswith("--output-dir=") for x in remaining):
        remaining+=["--output-dir","results/paise-reproduction"]
    sys.argv=[sys.argv[0],*remaining,"--mode",mode,"--offload-policy",policy]
    return run(label_prefix="paise")
if __name__=="__main__":raise SystemExit(main())
