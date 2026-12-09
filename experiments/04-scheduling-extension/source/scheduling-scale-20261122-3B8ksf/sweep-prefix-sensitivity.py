"""One-factor sensitivity for the immutable prefix on timed shape catalogs."""
import argparse
import csv
import importlib.util
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, read_profiles


def load():
    path=Path(__file__).with_name("choose-dual-prefix.py")
    spec=importlib.util.spec_from_file_location("dual_sensitivity_model",path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import timing equations")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    mod=load()
    rows=[]
    for folder in args.profiles:
        for (model,batch,context),tiers in read_profiles(folder).items():
            if (model,batch,context) not in (("gpt2_small",16,480),("llama2_7b",8,1024)):
                continue
            spec=SPECS[model]
            vary=((b,8192) for b in (800,900,1000,1100,1200,1400,1600))
            bank=((1000,b) for b in (0,512,1024,2048,4096,6144))
            for rate,cap in (*vary,*bank):
                hw=Hardware(HARDWARE)
                hw.gpu["memory_bandwidth_GBs"]=rate
                hw.pim["data_rows"]=cap
                for r in (32,100):
                    a=mod.select(hw,spec,batch,context,tiers,r,True,())
                    b=mod.select(hw,spec,batch,context,tiers,r,True,NAMES)
                    av=mod.estimate(hw,spec,batch,context,r,a,tiers,True)
                    bv=mod.estimate(hw,spec,batch,context,r,b,tiers,True)
                    if bv<=0:
                        raise ValueError("Nonpositive decode time")
                    rows.append(dict(model=model,batch=batch,context=context,tokens=r,gpu_GBps=rate,
                                     available_pim_rows=cap,as_mode=b[0].mode if b[2] else "gpu",
                                     av_mode=b[1].mode if b[3] else "gpu",as_layers=b[2],av_layers=b[3],
                                     resident_rows=b[0].row_count*b[2]+b[1].row_count*b[3],
                                     vs_tuned_whole_projection=av/bv))
    with args.output.open("x",newline="") as out:
        write=csv.DictWriter(out,fieldnames=list(rows[0]))
        write.writeheader()
        write.writerows(rows)
    print(f"{len(rows)} one-factor projections; native PIM service held fixed")


if __name__=="__main__":
    main()
