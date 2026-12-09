#!/usr/bin/env python3
"""Run one full GPT2 functional/device-resource migration fixture arm."""
import argparse,csv,hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests"),str(ROOT/"scripts")]
from paise.ablation_pilot import ResourceClock
import paise.ptp_fixture as fixture_factory
from paise.ptp_chunked_remap import ChunkTranslatedActiveShadow
fixture_factory.ActiveShadow=ChunkTranslatedActiveShadow  # this isolated worker only
from paise.ablation_joint import JointGPUFixtureExecutor as MigrationFixtureExecutor
from paise.model import SPECS,Transformer,KVCache,check_decode_workload
from paise.pretrained import GPT2Weights
from paise.hardware import Hardware
from paise.statistics import Statistics
from replay_pim_fp16 import PIMArithmeticReference
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--arm",required=True)
    p.add_argument("--batch",required=True,type=int);p.add_argument("--output",required=True);a=p.parse_args()
    planpath=Path(a.plan).resolve();plan=json.loads(planpath.read_text())
    if a.batch not in plan["batches"]:raise ValueError("undeclared batch")
    arm=next(x for x in plan["arms"] if x["id"]==a.arm)
    out=Path(a.output).resolve()
    if not out.is_relative_to(ROOT/"results"):raise ValueError("output outside research results")
    out.mkdir(exist_ok=False,parents=True)
    from dla_profile_cache import install
    # Reuse identical, signature-verified host profiling data. Resource costs
    # remain unchanged, and no native PIM execution is cached or claimed.
    install(ROOT,ROOT/"results/ablation-pilot-20261104/dla-cache",out/"dla-cache-audit.json")
    servicepath=Path(plan["service_model"]["path"])
    if sha(servicepath)!=plan["service_model"]["sha256"]:raise ValueError("service source changed")
    hw=Hardware(ROOT/plan["hardware"]);clock=ResourceClock(hw);stats=Statistics(clock)
    ex=MigrationFixtureExecutor(SPECS[plan["model"]],hw,stats,plan,arm,a.batch,
        json.loads(servicepath.read_text())[str(a.batch)],PIMArithmeticReference)
    weights=GPT2Weights(ROOT/plan["weights_dir"])
    if weights.sha256!=plan["weights_sha256"]:raise ValueError("wrong weights")
    model=Transformer(SPECS[plan["model"]],plan["seed"],ex,weights=weights)
    prompt=np.random.default_rng(plan["seed"]).integers(0,model.spec.vocab,
        (a.batch,plan["input_length"]),dtype=np.int64)
    cache=KVCache(model.spec,a.batch,plan["pim_kv_capacity"])
    start=time.monotonic();ex.set_phase("prefill");model.forward(prompt[:,:-1],cache)
    prefill=clock.now();ex.initialize_pilot(cache);initialization=clock.now()-prefill
    ex.set_phase("decode");stats.start=clock.now()
    tokens=[];logits=[];hidden=[];token=prompt[:,-1:]
    for step in range(plan["output_length"]):
        ex.set_phase("decode",step);z=model.forward(token,cache)[:,-1,:]
        token=np.argmax(z,axis=-1).astype(np.int64)[:,None]
        tokens.append(token[:,0].copy());logits.append(z.copy());hidden.append(model.last_hidden[:,0,:].copy())
        ex.after_token(step)
        print("JOINT_PROTO",a.arm,step,clock.now(),ex.fixture.fabric.active.generation,flush=True)
    stats.end=clock.now()
    workload=check_decode_workload(ex.calls,model.spec,plan["output_length"],plan["input_length"],a.batch)
    timing=stats.finish(out)
    with (out/"decisions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(ex.decisions[0]));w.writeheader();w.writerows(ex.decisions)
    np.savez(out/"numerical.npz",prompt=prompt,tokens=np.stack(tokens),logits=np.stack(logits),hidden=np.stack(hidden),
        k=cache.k[...,:cache.length,:],v=cache.v[...,:cache.length,:])
    result=dict(status="completed_joint_prototype",arm=arm,batch=a.batch,
        model=model.spec.as_dict(),input_length=plan["input_length"],output_length=plan["output_length"],
        precision=plan["precision"],seed=plan["seed"],weights_sha256=weights.sha256,
        hardware=hw.data,pim_kv_capacity=plan["pim_kv_capacity"],capacity=ex.fixture_capacity,
        timing=timing,prefill_ticks=prefill,initialization_ticks=initialization,
        C_fixture=ex.fixture.summary(),C_incremental_work=dict(ex.c_work),C_incremental_ticks=dict(ex.c_ticks),
        C_timeline=ex.c_timeline,checks=dict(ex.checks),workload=workload,
        decisions=Counter(x["resource"] for x in ex.decisions),
        numerical_sha256=sha(out/"numerical.npz"),plan_sha256=sha(planpath),wall_seconds=time.monotonic()-start,
        full_AR_graph=True,sampling_argmax_events_included=True,argmax_output_bytes_per_token=a.batch*8,
        runtime_host_driver_measured=False,new_live_PIM_execution=False,
        physical_C_fixture_remap=ex.fixture.fabric.completed_migrations>0,
        C_paper_layout=False,formal_three_mechanism_completed=False,
        scope="joint A/B/C leave-one-out prototypes at qualified GPU-attention point; no paper formula/layout chosen",
        prototype_joint_group=True,copy_engine="cached_per_grain_per_chunk",paper_B_formula_selected=False,
        source_sha256={n:sha(ROOT/n) for n in ("src/paise/ptp_fixture.py","src/paise/ablation_fixture.py",
            "scripts/ablation_fixture_worker.py","src/paise/ablation_pilot.py","src/paise/ablation_fixed.py",
            "src/paise/ptp_address.py","src/paise/ptp_remap.py","src/paise/ptp_resources.py",
            "src/paise/model.py","src/paise/layout.py","src/paise/hardware.py","tests/replay_pim_fp16.py",
            "src/paise/ablation_joint.py","src/paise/ptp_chunked_remap.py","scripts/ablation_joint_worker.py")})
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    if ex.checks["gpu_functional"]!=384 or ex.checks["logical_pim_arithmetic"]!=0:raise AssertionError("unqualified attention path")
    if ex.fixture.fabric.completed_migrations!=int(arm["C"]):raise AssertionError("missing/unexpected C switch")
    if arm["C"] and ex.c_work["mirror_write_bytes"]<=0:raise AssertionError("fixture did not exercise copied-word mirroring")
    print("JOINT_PROTO_COMPLETED",a.arm,timing["simulated_seconds"],dict(ex.c_work),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
