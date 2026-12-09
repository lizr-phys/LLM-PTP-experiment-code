"""Screen within-layer sub-batch placement without assuming device overlap."""
import argparse
import csv
from pathlib import Path

from admission import HARDWARE, NAMES, SPECS, Hardware, read_profiles


def gpu_time(hw, spec, count, context, op):
    if count==0:
        return 0
    heads = count*spec.heads
    items = heads*context*spec.head_dim
    q, z = heads*spec.head_dim, heads*context
    inputs, output = (q,z) if op=="AS" else (z,q)
    return hw.cost(2*(items+inputs),2*output,3*items,(output+3)//4).upper_ticks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profiles",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    catalog=read_profiles(args.profiles)
    hw=Hardware(HARDWARE)
    rows=[]
    for (name,batch,context),target in sorted(catalog.items()):
        spec=SPECS[name]
        for valid in target:
            for op in NAMES:
                full=target[valid][op]
                whole_gpu=gpu_time(hw,spec,batch,context,op)
                reference=min(whole_gpu,full.pim+full.mirror)
                for n in range(1,batch):
                    small=catalog.get((name,n,context),{}).get(valid)
                    if small is None:
                        continue
                    p=small[op]
                    gpu=gpu_time(hw,spec,batch-n,context,op)
                    # Include one materialized result join. A dispatcher using
                    # disjoint output views can remove it with verification.
                    cells=batch*spec.heads*(context if op=="AS" else spec.head_dim)
                    join=hw.cost(2*cells,2*cells,cells,(cells+255)//256).upper_ticks
                    serial=p.pim+p.mirror+gpu+join
                    overlap=min(gpu,p.core)
                    rows.append(dict(model=name,batch=batch,context=context,capacity=valid,
                                     operator=op,pim_requests=n,serial_ticks=serial,join_ticks=join,
                                     best_whole_ticks=reference,serial_ratio=reference/serial,
                                     core_overlap_upper_ratio=reference/(serial-overlap),
                                     overlap_ticks_to_5percent=max(0,serial-.95*reference),
                                     available_overlap_ticks=overlap,
                                     pim_rows=p.rows))
    if not rows:
        raise ValueError("No measured, matched sub-batch size")
    with args.output.open("x",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} sub-batch layouts. Overlap column is a conditional bound only.")

if __name__=="__main__":
    main()
