"""Export the measured candidate menu and expected allocations for C++ verification."""
import argparse
import importlib.util
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, read_profiles


def load():
    path=Path(__file__).with_name("choose-dual-prefix.py")
    spec=importlib.util.spec_from_file_location("bench_dual_prefix",path)
    if spec is None or spec.loader is None:
        raise ValueError("Missing admission reference")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs",type=Path,nargs="+")
    args=ap.parse_args()
    ctl=load()
    hw=Hardware(HARDWARE)
    for site in args.dirs:
        for (model,batch,context),tiers in sorted(read_profiles(site).items()):
            if len(tiers)<2:
                continue
            spec=SPECS[model]
            for tokens in (10,32,100,200,400):
                if context+tokens-1>spec.max_sequence:
                    continue
                choices=tuple(tuple(ctl.offer(hw,spec,op,kind,row[op],batch,context,tokens,True,.02,False)
                                    for kind in ("whole","prefix") for row in tiers.values())
                              for op in NAMES)
                as_offer,av_offer,nk,nv=ctl.select(hw,spec,batch,context,tiers,tokens,True,NAMES)
                a=choices[0].index(as_offer)
                v=choices[1].index(av_offer)
                print(f"{model}:B{batch}:C{context}:R{tokens}",spec.layers,hw.pim["data_rows"],tokens,
                      a,v,nk,nv)
                for lane in choices:
                    print(len(lane))
                    for offer in lane:
                        state=set(offer.active)
                        print(offer.row_count,repr(offer.gain),*(int(j in state) for j in range(tokens)))


if __name__=="__main__":
    main()
