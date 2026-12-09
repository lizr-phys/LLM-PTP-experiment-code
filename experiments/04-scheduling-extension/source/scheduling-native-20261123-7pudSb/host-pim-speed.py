"""Validate optional host compiler tuning against the pinned PIM simulator."""
import argparse
import json
from pathlib import Path
from time import monotonic, process_time

from admission import ROOT

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("library",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
import runpy
frozen=runpy.run_path(str(ROOT/"results/scheduling-scale-20261122-3B8ksf/frozen-kv.py"))
frozen["full"].LIBRARY=args.library
wall=monotonic()
cpu=process_time()
receipt=frozen["run"]("llama2_7b",1,128,256,[1,8,16],46302)
result=dict(receipt=receipt,host_wall_seconds=monotonic()-wall,host_cpu_seconds=process_time()-cpu,
            library=str(args.library))
with args.output.open("x") as fp:
    json.dump(result,fp,indent=2)
    fp.write("\n")
