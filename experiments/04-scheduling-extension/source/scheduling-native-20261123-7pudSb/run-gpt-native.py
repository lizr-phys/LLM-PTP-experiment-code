"""Continuous, full-graph native PIM run for the verified GPT-2 dual prefix."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic,thread_time_ns

import numpy as np

ROOT=Path("/home/lizr/projects/PAISE")
KNOWN=ROOT/"results/scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(KNOWN))

from admission import Allocation, HARDWARE, Hardware, NAMES, SPECS, read_profiles
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend
from prepared_dispatch import prepare


def define(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unavailable study module {path}")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


prefix=define("native_gpt_prefix",KNOWN/"frozen-kv.py")
helper=define("native_gpt_graph",KNOWN/"resume-gpt.py")


def digest_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check_timeline(events, begin, end):
    totals=Counter()
    cursor=begin
    for event in events:
        if cursor!=event["start_tick"] or event["end_tick"]-cursor!=event["duration_ticks"]:
            raise ValueError("Non-contiguous device timing")
        totals[event["category"]]+=event["duration_ticks"]
        cursor=event["end_tick"]
    if cursor!=end or sum(totals.values())!=end-begin:
        raise ValueError("Missing device ticks")
    return dict(totals)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    case=KNOWN/"gpt-b16-full"
    matched=json.loads((case/"inputs.json").read_text())
    ref=json.loads((case/"paper-ema/result.json").read_text())
    if (KNOWN/"gpt-b16-full.exit").read_text().strip()!="0":
        raise ValueError("A complete matched reference is required")
    model_name="gpt2_small"
    batch,context,steps=16,480,32
    expected=(model_name,batch,context,steps,matched["decode_input_sha256"])
    if tuple(ref[k] for k in ("model","batch","context","output_steps","decode_input_sha256"))!=expected:
        raise ValueError("The archived reference has different work")
    config=json.loads(prefix.full.BASELINE.read_text())
    weights=GPT2Weights(ROOT/config["weights_dir"])
    rng=np.random.default_rng(matched["seed"])
    prompt=rng.integers(100,5000,size=(batch,context-1),dtype=np.int32)
    tokens=rng.integers(100,5000,size=(batch,steps),dtype=np.int32)
    if (weights.sha256,prefix.full.digest(prompt),prefix.full.digest(tokens))!=tuple(
            matched[k] for k in ("weights_sha256","prompt_sha256","decode_input_sha256")):
        raise ValueError("The baseline prompt or model changed")
    args.output.mkdir(parents=True,exist_ok=False)
    plan_path=KNOWN/"gpt-b16-prepared-plan.json"
    base_plan=KNOWN/"native-gpt-holdout/b16-c480-k512/native.csv"
    evidence=dict(inputs=matched,reference=str(case/"paper-ema/result.json"),
                  reference_sha256=digest_file(case/"paper-ema/result.json"),
                  executable_sha256=digest_file(Path(__file__)),
                  plan_sha256=digest_file(plan_path),capacity_prior_sha256=digest_file(base_plan),
                  library_sha256=digest_file(prefix.full.LIBRARY),hardware_sha256=digest_file(HARDWARE))
    (args.output/"run-config.json").write_text(json.dumps(evidence,indent=2)+"\n")

    began=monotonic()
    spec=SPECS[model_name]
    model,cache=helper.prepare(spec,weights,prompt)
    if prefix.full.digest(cache.k[...,:cache.length,:],cache.v[...,:cache.length,:])!=matched["prefix_cache_sha256"]:
        raise ValueError("The initial KV differs")
    hw=Hardware(HARDWARE)
    backend=StudyBackend(hw,ROOT,prefix.full.LIBRARY)
    stats=Statistics(backend)
    z=read_profiles(KNOWN/"native-gpt-holdout")[(model_name,batch,context)][512]
    layout=Allocation(tuple(z[op] for op in NAMES),(spec.layers,spec.layers))
    if layout.used_rows()>hw.pim["data_rows"]:
        raise ValueError("The admitted prefix cannot fit")
    try:
        executor=prefix.FrozenKVExecutor(spec,hw,backend,stats,"paise",batch,context-1,"as_av",
                                         cache.capacity,frontend="atu_forward",output_path="active",
                                         atu_parameters=config["atu_parameters"],verify_pim=True,
                                         prefix_tokens=context-1,read_only=NAMES.values())
        model.exec=executor
        executor.load_plan(layout,cache,context)
        initialization=check_timeline(stats.events,0,backend.now())
        native_setup=backend.now()
        before=thread_time_ns()
        prepared=prepare(executor,context,steps,base_plan,plan_path)
        if any(route is not prepared[0] for route in prepared):
            raise ValueError("Placement is not constant for this qualified case")
        executor.plan=prepared[0]
        cpu=thread_time_ns()-before
        (args.output/"initialization.json").write_text(json.dumps(dict(
                native_ticks=native_setup,categories=initialization,host_admission_ns=cpu),indent=2)+"\n")
        timing=Counter()
        compared=0
        native_calls=0
        with (args.output/"steps.jsonl").open("x") as stream:
            for j in range(steps):
                before_checks=executor.pim_reference_checks
                answer,control,start=helper.advance(model,executor,cache,tokens,j,install_routes=False)
                checks=executor.pim_reference_checks-before_checks
                if checks!=2*spec.layers or control!=0:
                    raise ValueError("Missing native AS/AV or an unexpected scheduling action")
                stats_token=check_timeline(stats.events,start,backend.now())
                if any(e["name"].startswith(("kv.k.","kv.v.")) for e in stats.events):
                    raise ValueError("The read-only prefix was modified")
                timing.update(stats_token)
                native_calls+=checks
                chosen=np.argmax(answer,axis=-1)[:,0].tolist()
                compared+=sum(x==ref["argmax_sequences"][i][j] for i,x in enumerate(chosen))
                line=dict(step=j,context=context+j,verified_native_queries=checks,decoded_tokens=batch,
                          ticks=backend.now()-start,components=stats_token,model_calls=len(executor.calls),
                          output_hash=prefix.full.digest(answer),argmax=chosen)
                stream.write(json.dumps(line,separators=(",",":"))+"\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(f"NATIVE_FULL_TOKEN {j+1}/{steps} ticks={backend.now()-native_setup} checks={native_calls} "
                      f"elapsed={monotonic()-began:.1f}s",flush=True)
        final=backend.now()-native_setup
        if native_calls!=steps*spec.layers*2 or final!=sum(timing.values()):
            raise ValueError("Full graph outputs and ledger do not close")
        rate=hw.tick_hz
        common=ref["simulated_ticks"]+ref["initialization_ticks"]
        real_total=final+native_setup+cpu*rate/1e9
        report=dict(status="passed",model=model_name,batch=batch,context=context,steps=steps,
                    total_output_tokens=batch*steps,complete_layers=spec.layers,
                    native_pim_checks=native_calls,same_work_input_sha256=matched["decode_input_sha256"],
                    reference_argmax_matches=compared,native_decode_ticks=final,native_cold_ticks=final+native_setup,
                    gpu_model_scope="Matched architecture GPU timings; independent native PIM calls throughout all layers",
                    native_stage_ticks=dict(timing),layout_preparation_ticks=initialization,
                    host_admission_ns=cpu,baseline_total_ms=common/rate*1e3,
                    candidate_total_with_control_ms=real_total/rate*1e3,cold_speedup_with_control=common/real_total)
        (args.output/"result.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report),flush=True)
    finally:
        backend.close()


if __name__=="__main__":
    main()
