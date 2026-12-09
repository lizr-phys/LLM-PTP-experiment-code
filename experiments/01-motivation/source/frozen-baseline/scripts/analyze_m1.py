#!/usr/bin/env python3
"""Classify measured GPU adaptation without assigning fused-kernel time twice."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import m1_measure,dump_json,write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="append",required=True)
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run analysis on Ubuntu")
    out=(ROOT/a.output_dir).resolve()
    if not out.is_relative_to(ROOT):p.error("Stay inside PAISE")
    out.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for i,name in enumerate(a.run):
        run=(ROOT/name).resolve()
        if not run.is_relative_to(ROOT):p.error("Source must stay inside PAISE")
        summary,tokens,es=m1_measure(run)
        summaries.append(summary)
        write_csv(out/f"tokens-{i}.csv",tokens)
        write_csv(out/f"semantics-{i}.csv",es)
    write_csv(out/"summary.csv",summaries)
    dump_json(out/"summary.json",dict(status="measured",cases=summaries,
        clock="recorded gem5 ticks",host_time_is_device_latency=False,
        no_new_simulation=True,fused_time_split_claimed=False))
    print("M1_ANALYSIS",out)
if __name__=="__main__":main()
