"""Resume the interrupted GPT-2 arm, preserving every newly verified token."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import os

import numpy as np

from admission import HARDWARE, NAMES, ROOT, choose, read_profiles
from paise.ablation_reviewer import packed_attention
from paise.hardware import Hardware
from paise.model import FunctionalExecutor, KVCache, SPECS, Transformer, check_decode_workload
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


def load_original():
    path=Path(__file__).with_name("full-gpt.py")
    spec=importlib.util.spec_from_file_location("scale_full_graph",path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


full=load_original()
BASE_CONTEXT=480
BATCH=16
STEPS=32
SEED=93017
LAYERS=12


class ReconstructionBackend(StudyBackend):
    def load(self, name, layout):
        return [0]*6


class ReconstructedExecutor(full.CapacityExecutor):
    """Recover the numerical state only, using the original native run's bitwise oracle."""

    def _pim_attention(self,name,layer,cache,operand):
        self.note(name,layer,cache.shape)
        layout=self.layouts[layer,name]
        active=operand.shape[-1]
        vec=operand[:,:,0,:].reshape(layout.matrices,active)
        packed=layout.inputs(np.pad(vec,((0,0),(0,layout.cols-active))))
        rows=cache.shape[2] if name==NAMES["AS"] else None
        result=packed_attention(layout,packed,rows)
        return result.reshape(self.batch,self.spec.heads,1,-1)

    def kv_update(self,layer,k,v,start,cache):
        FunctionalExecutor.kv_update(self,layer,k,v,start,cache)
        for name,x in ((NAMES["AS"],k),(NAMES["AV"],v)):
            if not self.is_pim(name,layer):
                continue
            layout=self.layouts[layer,name]
            changes=x[:,:,0,:].reshape(layout.matrices,self.spec.head_dim)
            if name==NAMES["AS"]:
                layout.k_update(start,changes)
            else:
                layout.v_update(start,changes)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_prior(path):
    tape=[]
    text=path.read_text()
    expr=r"^DECODE candidate (\d+)/32 (\d+) ticks pim_checks=(\d+)"
    for hit in re.finditer(expr,text,re.M):
        finished,ticks,pim=map(int,hit.groups())
        before=tape[-1]["sum_ticks"] if tape else 0
        if finished!=len(tape)+1 or ticks<=before or pim!=finished*LAYERS:
            raise ValueError("The interrupted log has a gap or unverified result")
        tape.append(dict(step=finished-1,ticks=ticks-before,sum_ticks=ticks,pim_checks=LAYERS))
    if not tape:
        raise ValueError("No completed candidate step to recover")
    return tape


def load_checkpoint(path):
    if not path.exists():
        return []
    with path.open("rb+") as source:
        raw=source.read()
        if raw and not raw.endswith(b"\n"):
            valid=raw.rfind(b"\n")+1
            source.truncate(valid)
            raw=raw[:valid]
        rows=[json.loads(line) for line in raw.splitlines()]
    if any(b["step"]!=a["step"]+1 for a,b in zip(rows,rows[1:])):
        raise ValueError("Resumed steps are not contiguous")
    return rows


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record,separators=(",",":"))+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare(spec,weights,prompt):
    model=Transformer(spec,weights=weights)
    cache=KVCache(spec,BATCH,BASE_CONTEXT+STEPS-1)
    for start in range(0,prompt.shape[1],32):
        model.forward(prompt[:,start:start+32],cache)
        model.last_attention.clear()
        model.exec.calls.clear()
        print(f"PREFILL {cache.length}/{prompt.shape[1]}",flush=True)
    return model,cache


def executor(cls, spec, hw, backend, config, cache):
    stats=Statistics(backend)
    return cls(spec,hw,backend,stats,"paise",BATCH,BASE_CONTEXT-1,"as_av",cache.capacity,
               frontend="atu_forward",output_path="active",atu_parameters=config["atu_parameters"],
               verify_pim=True)


def advance(model,exe,cache,tokens,step,*,install_routes=True):
    if cache.length!=BASE_CONTEXT+step-1:
        raise ValueError("Wrong restored context")
    exe.calls.clear()
    exe.stats.events.clear()
    if install_routes:
        began=time.thread_time_ns()
        exe.next_token(step,BASE_CONTEXT)
        control=time.thread_time_ns()-began
    else:
        # The data-plane route stays installed. Only record the current token
        # for the simulator's ledger, as in the original forward graph.
        exe.set_phase("decode",step)
        control=0
    start=exe.backend.now()
    output=model.forward(tokens[:,step:step+1],cache)
    if not np.isfinite(output).all():
        raise ValueError("A restored output is not finite")
    calls=[row|{"token":0} for row in exe.calls]
    [checked]=check_decode_workload(calls,model.spec,1,BASE_CONTEXT+step,BATCH)
    if not checked["complete"]:
        raise ValueError("Incomplete decoder graph")
    return output,control,start


def timed_step(model,exe,cache,tokens,step,expected_checks):
    old=exe.pim_reference_checks
    output,control,start=advance(model,exe,cache,tokens,step)
    count=exe.pim_reference_checks-old
    if count!=expected_checks:
        raise ValueError("Expected the full AS path on every decoder layer")
    parts=Counter()
    cursor=start
    for event in exe.stats.events:
        if event["start_tick"]!=cursor:
            raise ValueError("Unclosed segment timing")
        parts[event["category"]]+=event["duration_ticks"]
        cursor=event["end_tick"]
    if cursor!=exe.backend.now() or cursor-start!=sum(parts.values()):
        raise ValueError("Missing recorded device time")
    return dict(step=step,context=BASE_CONTEXT+step,ticks=cursor-start,control_ns=control,
                pim_checks=count,calls=len(exe.calls),parts=dict(parts),
                logits_sha256=full.digest(output),argmax=np.argmax(output,axis=-1)[:,0].tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    previous=args.study/"gpt-b16-full"
    input_info=json.loads((previous/"inputs.json").read_text())
    old_ema=json.loads((previous/"paper-ema/result.json").read_text())
    if (old_ema["model"],old_ema["batch"],old_ema["context"],old_ema["output_steps"])!=(
            "gpt2_small",BATCH,BASE_CONTEXT,STEPS):
        raise ValueError("The stored comparison has different work")
    source=args.study/"gpt-b16-full.log"
    tape=read_prior(source)
    split=len(tape)-1
    args.output.mkdir(parents=True,exist_ok=True)
    state=args.output/"run.json"
    records=args.output/"verified-tokens.jsonl"
    checked=load_checkpoint(records)
    if checked and checked[0]["step"]!=split:
        raise ValueError("The restored prefix changed between sessions")
    if checked and checked[-1]["step"]>=STEPS-1:
        raise ValueError("All live steps already exist. Aggregate the journal.")
    if not state.exists():
        state.write_text(json.dumps(dict(split=split,source_sha256=sha256(source),
                              input_sha256=input_info["decode_input_sha256"],
                              numerical_policy="PIM numerical oracle for cache reconstruction"),indent=2)+"\n")
    saved=json.loads(state.read_text())
    if saved["source_sha256"]!=sha256(source) or saved["split"]!=split:
        raise ValueError("The interrupted log was changed")
    resume_at=checked[-1]["step"] if checked else split

    config=json.loads(full.BASELINE.read_text())
    spec=SPECS["gpt2_small"]
    hw=Hardware(HARDWARE)
    tiers=read_profiles(args.study/"native-gpt")[spec.name,BATCH,BASE_CONTEXT]
    started=time.thread_time_ns()
    plan=choose(tiers,BASE_CONTEXT,STEPS,spec.layers,hw.pim["data_rows"],True,guard=.02,growth=True)
    planner_ns=time.thread_time_ns()-started
    if plan.counts!=(LAYERS,0) or plan.profiles[0].capacity!=512:
        raise ValueError("The original candidate route cannot be reconstructed")
    weights=GPT2Weights(ROOT/config["weights_dir"])
    rng=np.random.default_rng(SEED)
    prompt=rng.integers(100,5000,size=(BATCH,BASE_CONTEXT-1),dtype=np.int32)
    tokens=rng.integers(100,5000,size=(BATCH,STEPS),dtype=np.int32)
    shared=(weights.sha256,full.digest(prompt),full.digest(tokens))
    if shared!=tuple(input_info[k] for k in ("weights_sha256","prompt_sha256","decode_input_sha256")):
        raise ValueError("Weights or paired inputs changed")
    model,cache=prepare(spec,weights,prompt)
    recovered_hash=full.digest(cache.k[...,:cache.length,:],cache.v[...,:cache.length,:])
    if recovered_hash!=input_info["prefix_cache_sha256"]:
        raise ValueError("The regenerated prompt state differs")
    restore=executor(ReconstructedExecutor,spec,hw,ReconstructionBackend(hw,ROOT),config,cache)
    model.exec=restore
    with redirect_stdout(sys.stderr):
        restore.load_plan(plan,cache,BASE_CONTEXT)
    for step in range(resume_at+1):
        result,_,_=advance(model,restore,cache,tokens,step)
        print(f"RECONSTRUCT {step+1}/{resume_at+1}",flush=True)
    expected=full.digest(result)
    # Keep only state before the overlapping token. Forward writes that slot
    # again. Both the restored PIM image and the query use this exact prefix.
    cache.length-=1
    restored_state=full.digest(cache.k[...,:cache.length,:],cache.v[...,:cache.length,:])
    del restore

    backend=StudyBackend(hw,ROOT,full.LIBRARY)
    try:
        exe=executor(full.CapacityExecutor,spec,hw,backend,config,cache)
        model.exec=exe
        exe.load_plan(plan,cache,BASE_CONTEXT+resume_at)
        readmission=backend.now()
        boundary=timed_step(model,exe,cache,tokens,resume_at,LAYERS)
        before=checked[-1] if checked else tape[split]
        deviation=abs(boundary["ticks"]-before["ticks"])/before["ticks"]
        if boundary["logits_sha256"]!=expected or (checked and checked[-1]["logits_sha256"]!=expected):
            raise ValueError("Checkpoint reconstruction changed native logits at the overlap")
        if deviation>.005:
            raise ValueError(f"Timing at the overlap changed by {deviation:.3%}")
        append(args.output/"recoveries.jsonl",dict(step=resume_at,planning_ns=planner_ns,
                    restored_cache_sha256=restored_state,native_setup_ticks=readmission,
                    timing_fraction_difference=deviation,repeated_logits_bitwise=True))
        if not checked:
            append(records,boundary)
        print(f"BOUNDARY {resume_at+1}/{STEPS} bitwise logits; timing delta {deviation:.4%}",flush=True)
        for step in range(resume_at+1,STEPS):
            row=timed_step(model,exe,cache,tokens,step,LAYERS)
            append(records,row)
            print(f"NATIVE_TOKEN {step+1}/{STEPS} ticks={row['ticks']} checks={row['pim_checks']}",flush=True)
    finally:
        backend.close()


if __name__=="__main__":
    main()
