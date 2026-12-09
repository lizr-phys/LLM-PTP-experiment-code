"""Measure whole-AV mirror costs for the same-info EMA control."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
NATIVE = run_path(str(HERE/"run-llama-hybrid-endpoints.py"))
WORK = NATIVE["WORK"]
FROZEN = WORK["FROZEN"]
NAMES = WORK["NAMES"]
TARGET = HERE/"llama-c1024-r200-whole-av"
B,C,R = (NATIVE[k] for k in ("B","C","R"))
SEEDS = NATIVE["SEEDS"]
CONTEXTS = NATIVE["CONTEXTS"]
BINARY = HERE/"fast-host-build/libpaise_study.so"


def measure(spec, hw, plan, arrays, live, config):
    backend = WORK["StudyBackend"](hw,WORK["ROOT"],BINARY)
    stats = WORK["Statistics"](backend)
    kv = WORK["KVCache"](spec,B,live)
    k,v,q = arrays
    query = q[...,live-1:live,:]
    exe = FROZEN.full.CapacityExecutor(
        spec,hw,backend,stats,"paise",B,C-1,"as_av",live,
        frontend="atu_forward",output_path="active",atu_parameters=config,verify_pim=True)
    try:
        kv.length = live-1
        for dst,src in ((kv.k,k),(kv.v,v)):
            dst[0,...,:live-1,:] = src[...,:live-1,:]
        exe.load_plan(plan,kv,live)
        setup = WORK["parts"](stats,0)
        final_k,final_v = k[...,live-1:live,:],v[...,live-1:live,:]
        all_k,all_v = kv.write(0,final_k,final_v,live-1)
        stats.events.clear()
        exe.next_token(live-C,C)
        begin = backend.now()
        exe.kv_update(0,final_k,final_v,live-1,kv)
        scores = exe.scores(0,all_k,query)
        probabilities = NATIVE["softmax"]((scores.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                                           np.ones((1,1,1,live),dtype=bool))
        values = exe.values(0,all_v,probabilities)
        expected_scores = np.einsum("bhsd,bhtd->bhts",all_k.astype(np.float32),
                                     query.astype(np.float32),optimize=True)
        expected_values = np.einsum("bhts,bhsd->bhtd",probabilities.astype(np.float32),
                                     all_v.astype(np.float32),optimize=True)
        if (not np.allclose(scores,expected_scores,atol=.004,rtol=.02)
                or not np.allclose(values,expected_values,atol=.004,rtol=.02)
                or exe.pim_reference_checks!=2):
            raise ValueError("Native whole-AS or whole-AV arithmetic differs from its independent reference")
        ops = Counter()
        for event in stats.events:
            ops[event["name"]] += event["duration_ticks"]
        phases = WORK["parts"](stats,begin)
        if (sum(ops.values()) != sum(phases.values())
                or any(ops[key]<=0 for key in ("kv.k.write","kv.v.write","as.kernel","av.kernel"))
                or any(k.endswith((".suffix",".join")) for k in ops)):
            raise ValueError("Unclosed whole-K/V timing or missing mutable V maintenance")
        return dict(setup_ticks=setup,operations=dict(ops),timing=phases,queries=2,
                    as_max_error=float(np.max(np.abs(scores.astype(np.float32)-expected_scores))),
                    av_max_error=float(np.max(np.abs(values.astype(np.float32)-expected_values))))
    finally:
        backend.close()


def resources():
    spec,hw,picker,_,hybrid,_,_,_ = NATIVE["calibration"]()
    from guarded_cost import build_workload, matching_info_plan
    prices = WORK["read_profiles"](WORK["PROFILE"]/"native-llama")[(spec.name,B,C)]
    pricing_hw = WORK["Hardware"](WORK["HARDWARE"])
    pricing_hw.dla_model = None
    matched,score = matching_info_plan(picker,pricing_hw,
                    build_workload(picker,pricing_hw,(spec.name,B,C),R,prices),prices)
    if (matched.counts != (spec.layers,spec.layers)
            or matched.profiles != hybrid.profiles or matched.used_rows()>hw.pim["data_rows"]):
        raise ValueError("The same-information comparator did not get the candidate physical formats")
    predictor = {name: dict(pim_ticks=p.native,runtime_ticks=p.pim-p.native+p.mirror,gpu_ticks=p.gpu)
                 for name,p in zip(NAMES.values(),matched.profiles,strict=True)}
    one = WORK["Allocation"](matched.profiles,(1,1))
    return spec,hw,one,score,predictor


def main(seed, live):
    spec,hw,one,scores,forecast = resources()
    TARGET.mkdir(exist_ok=True)
    out = TARGET/f"seed-{seed}-context-{live}.json"
    if out.exists():
        print(f"Previously recorded {seed} C{live}",flush=True)
        return
    source = NATIVE["OUT"]/f"seed-{seed}-context-{live}.json"
    earlier = NATIVE["load"](source)
    if (earlier["seed"],earlier["context"]) != (seed,live):
        raise ValueError("The original and whole-AV samples must share the same input and context")
    arrays = NATIVE["input_tensors"](spec,seed)
    config = NATIVE["load"](FROZEN.full.BASELINE)["atu_parameters"]
    row = measure(replace(spec,layers=1),hw,one,arrays,live,config)
    row.update(status="passed",alignment=earlier["context"],seed=seed,context=live,
               whole_av_capacity=one.profiles[1].capacity,
               pre_calibrated_scores=list(scores),pre_calibrated_costs=forecast,
               matched_prior_input_sha256=NATIVE["digest"](source),hardware_sha256=NATIVE["digest"](hw.path),
               backend_sha256=NATIVE["digest"](BINARY),source_sha256=NATIVE["digest"](Path(__file__)))
    NATIVE["save"](out,row)
    print(seed,live,sum(row["timing"].values()),row["operations"]["kv.v.write"],flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--context",type=int,choices=CONTEXTS,required=True)
    args = parser.parse_args()
    main(args.seed,args.context)
