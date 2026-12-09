"""Verify the prepared token placements against the dynamic path on the same object."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import thread_time_ns
from statistics import median

from admission import HARDWARE, Hardware, NAMES, SPECS
from prepared_dispatch import generate, prepare


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--existing",action="store_true")
    args=ap.parse_args()
    folder=Path(__file__).parent
    path=folder/"replay-full-prefix.py"
    spec=importlib.util.spec_from_file_location("prepared_native_model",path)
    if spec is None or spec.loader is None:
        raise ValueError("Missing timed model")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    shape=SPECS["gpt2_small"]
    b,c,r=16,480,32
    hw=Hardware(HARDWARE)
    source=folder/"native-gpt-holdout/b16-c480-k512/native.csv"
    receipt=module.prepare_receipt(source)
    backend=module.ModelBackend(hw,module.ROOT)
    stat=module.Statistics(backend)
    config=json.loads(module.frozen.full.BASELINE.read_text())
    e=module.ReplayedPrefix(shape,hw,backend,stat,"paise",b,c-1,"as_av",c+r-1,
                   frontend="atu_forward",output_path="active",atu_parameters=config["atu_parameters"],
                   prefix_tokens=c-1,read_only=NAMES.values(),receipt=receipt,
                   prefix_profile={name:sum(receipt[name].values()) for name in NAMES.values()})
    e.capacity=dict.fromkeys(NAMES.values(),512)
    e.resident={l:dict.fromkeys(NAMES.values(),True) for l in range(shape.layers)}
    if not args.existing:
        generate(e,c,r,source,args.output)
    prepared=prepare(e,c,r,source,args.output)
    for j,expected in enumerate(prepared):
        e.next_token(j,c)
        if e.plan!=expected:
            raise ValueError(f"Cached route does not match j={j}")
    fresh=[]
    cached=[]
    for _ in range(111):
        e.prepared_routes=None
        t=thread_time_ns()
        for j in range(r):
            e.next_token(j,c)
        fresh.append(thread_time_ns()-t)
        e.prepared_routes=prepared
        e.prepared_context=c
        t=thread_time_ns()
        for j in range(r):
            e.next_token(j,c)
        cached.append(thread_time_ns()-t)
    print(json.dumps(dict(status="passed",steps=r,layers=shape.layers,compared_choices=2*r*shape.layers,
                          baseline_python_ns=median(fresh),prepared_python_ns=median(cached)),
                     indent=2))


if __name__=="__main__":
    main()
