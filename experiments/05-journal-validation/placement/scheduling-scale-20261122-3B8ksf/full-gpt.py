"""Paired whole GPT-2 decode with a live native attention engine and a fixed schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from admission import HARDWARE, NAMES, ROOT, choose, layout_for, paise_reference, read_profiles
from paise.active_study import ActiveStudyExecutor
from paise.hardware import Hardware
from paise.model import KVCache, SPECS, Transformer, check_decode_workload
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend

LIBRARY = ROOT / "build/active-remap/libpaise_study.so"
BASELINE = ROOT / "configs/experiments/ablation_iccd_20261117.json"


def digest(*arrays):
    checksum=hashlib.sha256()
    for a in arrays:
        checksum.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return checksum.hexdigest()


class CapacityExecutor(ActiveStudyExecutor):
    """One resident capacity per operator, shared with the existing ATU path."""

    def load_plan(self, placement, cache, context):
        self.capacity = dict(zip(NAMES.values(),(p.capacity for p in placement.profiles),strict=True))
        self.resident = {layer:{name:layer<count for name,count in
                                zip(NAMES.values(),placement.counts,strict=True)}
                         for layer in range(self.spec.layers)}
        self.set_phase("initialization")
        for layer, row in self.resident.items():
            for op,name in NAMES.items():
                if not row[name]:
                    continue
                cap = self.capacity[name]
                lay = layout_for(op,self.spec,self.hw,self.batch,cap)
                size = cache.length
                if size != context-1 or cap<context:
                    raise ValueError("Cannot initialize the admitted PIM prefix")
                items = self.batch*self.spec.heads
                d = self.spec.head_dim
                if op=="AS":
                    dense = np.zeros((items,cap,d), dtype=np.float16)
                    dense[:, :size] = cache.k[layer, :, :, :size].reshape(items,size,d)
                else:
                    dense = np.zeros((items,d,cap), dtype=np.float16)
                    dense[:, :, :size] = cache.v[layer, :, :, :size].reshape(items,size,d).transpose(0,2,1)
                lay.pack(dense)
                self.layouts[layer,name] = lay
                cost = self.hw.dla(items*size*d*2,lay.image.size,lay.physical_bytes)
                self.stats.gpu(name+".pack","dla",layer,cost)
                self.io_event(name+".load","transfer",layer,
                              lambda:self.backend.load(f"{layer}.{name}",lay),kind="load")
                self.stats.gpu(name+".map","atu_setup",layer,self.atu.install_cost([lay]))
            print(f"RESIDENT layer={layer} PIM={sum(row.values())}",flush=True)

    def next_token(self, step, context):
        current = context+step
        self.plan = {layer:{name:"pim" if resident and current<=self.capacity[name] else "gpu"
                            for name,resident in row.items()} for layer,row in self.resident.items()}
        self.set_phase("decode",step)


def run(model, initial, tokens, plan, scores, args, hw, frontend, policy, directory):
    directory.mkdir()
    started=time.monotonic()
    library=LIBRARY if any(plan.counts) else None
    backend=StudyBackend(hw,ROOT,library)
    stats=Statistics(backend)
    profile = {name:{"pim_ticks":p.native,"runtime_ticks":p.pim-p.native+p.mirror,"gpu_ticks":p.gpu}
               for name,p in zip(NAMES.values(),plan.profiles,strict=True)}
    exe=CapacityExecutor(model.spec,hw,backend,stats,"paise",args.batch,args.context-1,"as_av",
                        initial.capacity,frontend="atu_forward",output_path="active",
                        atu_parameters=frontend,verify_pim=True,feedback_rule=policy,
                        feedback_window=8,native_profile=profile)
    exe.static_scores=dict(zip(NAMES.values(),scores,strict=True))
    model.exec=exe
    cache=KVCache(model.spec,args.batch,initial.capacity)
    for target,source in ((cache.k,initial.k),(cache.v,initial.v)):
        target[...,:initial.length,:]=source[...,:initial.length,:]
    cache.length=initial.length
    observed=[]
    try:
        exe.load_plan(plan,cache,args.context)
        stats.start=backend.now()
        for j in range(args.tokens):
            exe.next_token(j,args.context)
            if cache.length!=args.context+j-1:
                raise ValueError("Data and device plan disagree on current context")
            logits = model.forward(tokens[:,j:j+1],cache)
            if not np.isfinite(logits).all() or logits.shape != (args.batch,1,model.spec.vocab):
                raise ValueError("Invalid decode logits")
            observed.append(np.argmax(logits,axis=-1)[:,0])
            elapsed=backend.now()-stats.start
            print(f"DECODE {directory.name} {j+1}/{args.tokens} {elapsed} ticks "
                  f"pim_checks={exe.pim_reference_checks} elapsed={time.monotonic()-started:.1f}s",flush=True)
        stats.end=backend.now()
        info=check_decode_workload(exe.calls,model.spec,args.tokens,args.context,args.batch)
        if len(info)!=args.tokens or any(not row["complete"] for row in info):
            raise ValueError(f"Unexpected model coverage {info}")
        result=stats.finish(directory)
        expect=sum(min(args.tokens,max(0,p.capacity-args.context+1))*n
                   for p,n in zip(plan.profiles,plan.counts,strict=True))
        if policy=="static" and exe.pim_reference_checks!=expect:
            raise ValueError("The live candidate skipped expected PIM computations")
        result |= dict(policy=policy, model=model.spec.name,output_steps=args.tokens,batch=args.batch,
                       context=args.context,projection_budget=args.budget,verified=info,
                       data_kind="full pretrained GPT-2 with deterministic teacher-forced decode",
                       pim_checks=exe.pim_reference_checks,estimated_resident_rows=plan.used_rows(),
                       as_capacity=plan.profiles[0].capacity if plan.counts[0] else 0,
                       av_capacity=plan.profiles[1].capacity if plan.counts[1] else 0,
                       initialization_ticks=stats.start,decode_input_sha256=digest(tokens),
                       argmax_sequences=np.stack(observed,axis=1).tolist(),
                       wall_seconds=time.monotonic()-started)
        (directory/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        return result
    finally:
        backend.close()
        model.last_attention.clear()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--batch",type=int,required=True)
    parser.add_argument("--context",type=int,required=True)
    parser.add_argument("--tokens",type=int,required=True)
    parser.add_argument("--budget",type=int,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    spec=SPECS["gpt2_small"]
    if not 1<=args.tokens<=args.budget or not 2<=args.context<=spec.max_sequence-args.budget+1:
        raise ValueError("Invalid same-work length or admission budget")
    config=json.loads(BASELINE.read_text())
    hw=Hardware(HARDWARE)
    copy_model=Hardware(HARDWARE)
    copy_model.dla_model=None
    tiers=read_profiles(args.train)[spec.name,args.batch,args.context]
    wide=max(tiers)
    ref,scores=paise_reference(tiers[wide],copy_model,spec,args.batch,args.context,wide)
    control_start=time.thread_time_ns()
    new=choose(tiers,args.context,args.budget,spec.layers,hw.pim["data_rows"],True,guard=.02,growth=True)
    planner_ns=time.thread_time_ns()-control_start

    args.output.mkdir(parents=True,exist_ok=False)
    weights=GPT2Weights(ROOT/config["weights_dir"])
    model=Transformer(spec,weights=weights)
    rng=np.random.default_rng(args.seed)
    prompt=rng.integers(100,5000,size=(args.batch,args.context-1),dtype=np.int32)
    tokens=rng.integers(100,5000,size=(args.batch,args.tokens),dtype=np.int32)
    cache=KVCache(spec,args.batch,args.context+args.tokens-1)
    for offset in range(0,prompt.shape[1],32):
        model.forward(prompt[:,offset:offset+32],cache)
        model.last_attention.clear()
        model.exec.calls.clear()
        print(f"PREFILL {cache.length}/{prompt.shape[1]}",flush=True)
    quality=dict(seed=args.seed,prompt_sha256=digest(prompt),decode_input_sha256=digest(tokens),
                 prefix_cache_sha256=digest(cache.k[...,:cache.length,:],cache.v[...,:cache.length,:]),
                 weights_sha256=weights.sha256,planner_ns=planner_ns,wide_capacity=wide,
                 native_profile_input_seeds=sorted({record["seed"] for record in tiers.values()}))
    (args.output/"inputs.json").write_text(json.dumps(quality,indent=2)+"\n")
    ema=run(model,cache,tokens,ref,scores,args,hw,config["atu_parameters"],"algorithm1_subtract",
            args.output/"paper-ema")
    selected=run(model,cache,tokens,new,scores,args,hw,config["atu_parameters"],"static",args.output/"candidate")
    cold_ema=ema["simulated_ticks"]+ema["initialization_ticks"]
    cold_new=selected["simulated_ticks"]+selected["initialization_ticks"]
    print(json.dumps(dict(valid=True,decode_speedup=ema["simulated_ticks"]/selected["simulated_ticks"],
                          admission_plus_decode_speedup=cold_ema/cold_new,
                          equal_argmax_sequences=ema["argmax_sequences"]==selected["argmax_sequences"],
                          candidate_checks=selected["pim_checks"])),flush=True)


if __name__=="__main__":
    main()
