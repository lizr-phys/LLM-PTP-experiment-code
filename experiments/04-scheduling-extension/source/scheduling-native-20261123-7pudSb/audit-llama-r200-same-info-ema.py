"""Price the same-information EMA against the sampled R200 candidate ledger."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
PRICE = run_path(str(HERE/"audit-llama-r200-sampled-grid.py"))
PROBE = run_path(str(HERE/"probe-llama-r200-whole-av.py"))
B,C,R = (PROBE[k] for k in ("B","C","R"))
WORK = PROBE["WORK"]
READ = PRICE["load"]
OPERATORS = tuple(PROBE["NAMES"].values())
UPDATE_PHASES = ("wait","rmw_read","merge","write")
HAS_NATIVE_TIME = PRICE["native_events"] | {f"kv.v.{key}" for key in UPDATE_PHASES}


def replay_prices(hw):
    rows = []
    source = PROBE["NATIVE"]
    wanted = [(seed,c) for seed in PROBE["SEEDS"] for c in PROBE["CONTEXTS"]]
    for seed,c in wanted:
        name = f"seed-{seed}-context-{c}.json"
        r = READ(PROBE["TARGET"]/name)
        if (r["status"]!="passed" or (r["seed"],r["context"])!=(seed,c)
                or r["queries"]!=2 or r["whole_av_capacity"]!=1280):
            raise ValueError("The native whole-AV cell failed shape or output coverage")
        if (r["matched_prior_input_sha256"]!=source["digest"](source["OUT"]/name)
                or r["hardware_sha256"]!=source["digest"](hw.path)
                or r["backend_sha256"]!=source["digest"](PROBE["BINARY"])):
            raise ValueError("The whole-AV cell used a different physical experiment")
        rows.append(r)
    cheapest = {step:min(r["operations"].get(step,0) for r in rows) for step in sorted(HAS_NATIVE_TIME)}
    initial = [r["setup_ticks"] for r in rows if r["context"]==C]
    setup = {key:min(r.get(key,0) for r in initial) for key in ("transfer","sync")}
    return dict(steps=[dict(operations=cheapest)]*R,setup=setup),rows


def price(spec,hw,plan,initial,forecast,native,feedback_rule):
    backend = WORK["StudyBackend"](hw,WORK["ROOT"])
    stats = WORK["Statistics"](backend)
    counter = Counter()
    one = replace(spec,layers=1)
    kw = dict(frontend="atu_forward",output_path="active",verify_pim=False,native_trace=native,
              atu_parameters=READ(PROBE["FROZEN"].full.BASELINE)["atu_parameters"],
              feedback_rule=feedback_rule,feedback_smoothing=.8,feedback_window=8,native_profile=forecast)
    exe = PRICE["Original"](one,hw,backend,stats,"paise",B,C-1,"as_av",C+R-1,**kw)
    exe.static_scores=dict(zip(OPERATORS,initial,strict=True))
    model = WORK["Transformer"](spec,weights=PRICE["ShapeWeights"](),executor=exe)
    cache = WORK["KVCache"](one,B,C+R-1)
    cache.length = C-1
    dummy = np.zeros((B,1,spec.hidden),np.float16)
    per_slot = []
    try:
        with redirect_stdout(StringIO()):
            exe.load_plan(plan,cache,C)
            for name,t in native["setup"].items():
                if t:
                    exe.recorded_event("native.initial."+name,name,-1,t)
            setup = WORK["parts"](stats,0)
            for j in range(R):
                stats.events.clear()
                exe.calls.clear()
                start = backend.now()
                exe.next_token(j,C)
                model.forward_layer(dummy,cache,0,C+j-1)
                if tuple(row["name"] for row in exe.calls)!=WORK["LAYER_CALLS"]:
                    raise ValueError("Incomplete whole-AV architecture price")
                operations = PRICE["step_operations"](stats.events)
                if any(k not in operations for k in ("kv.k.write","kv.v.write")):
                    raise ValueError("An EMA route omitted a live mirror")
                result = WORK["parts"](stats,start)
                counter.update(result)
                per_slot.append(operations)
        return dict(setup=setup,decode=dict(counter),device_routes=exe.feedback_rows,operations=per_slot)
    finally:
        backend.close()


def check_points(replayed, samples):
    selected = ("kv.","as.","av.")
    skip_feedback = (".placement",".feedback")
    for receipt in samples:
        step = receipt["context"]-C
        row = replayed["operations"][step]
        members = {k:v for k,v in row.items()
                   if (k.startswith(selected) or k in OPERATORS) and not k.endswith(skip_feedback)}
        for k in HAS_NATIVE_TIME:
            members.pop(k,None)
            if receipt["operations"].get(k):
                members[k] = receipt["operations"][k]
        expected = {k:v for k,v in receipt["operations"].items() if v}
        if members != expected:
            raise ValueError(f"Whole-AV witness C{receipt['context']} disagrees with graph prices")
    for receipt in samples:
        if receipt["context"]==C and any(
                receipt["setup_ticks"][k]!=replayed["setup"][k] for k in ("dla","atu_setup")):
            raise ValueError("Cold whole-AV install times do not match")


def main(out):
    spec,hw,plan,initial,predictor = PROBE["resources"]()
    native,rows = replay_prices(hw)
    default = price(spec,hw,plan,initial,predictor,native,"algorithm1_subtract")
    recording = default if all(r["resource"]=="pim" for r in default["device_routes"]) else (
        price(spec,hw,plan,initial,predictor,native,"static"))
    check_points(recording,rows)
    prior = READ(HERE/"llama-r200-sampled-grid/result.json")
    shared = prior["shared_prefill_ticks"]
    gpu_edge = sum(PRICE["price_edges"](spec,hw).values())*R
    same = shared+gpu_edge+spec.layers*(sum(default["setup"].values())+sum(default["decode"].values()))
    base,new = [prior["policies"][k]["whole_request_ticks"] for k in ("manuscript-ema","hybrid")]
    new += prior["gate_lookup_ticks"]
    paise=prior["reconstructed_paise_ticks"]
    select = Counter((row["operator"],row["resource"]) for row in default["device_routes"])
    if sum(select.values())!=2*R:
        raise ValueError("Same-info method must select after each completed attention phase")
    result = dict(status="passed",
                  scope="Same native sampling grid, whole versus immutable AV with the same compact prior and row footprint",
                  batch=B,context=C,steps=R,depth=spec.layers,
                  timing_assumption="Baseline min native phase envelope and candidate max native phase envelope",
                  same_info_gpu_and_pim={f"{op}.{device}":count for (op,device),count in select.items()},
                  shared_prefill_ticks=shared,request_ticks=dict(paise=paise,ema=base,same_info_ema=same,hybrid=new),
                  normalized_to_paise=dict(paise=1.,ema=base/paise,same_info_ema=same/paise,hybrid=new/paise),
                  hybrid_improvement_over_same_info_ema=1-new/same,
                  whole_layout_ticks=default["setup"],whole_decode_layer_ticks=default["decode"],
                  last_av_lane_tick_costs={str(r["seed"]):{k:v for k,v in r["operations"].items()
                                                         if k.startswith("kv.v.")}
                                           for r in rows if r["context"]==C+R-1})
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
