"""Execute the full GPT-2 graph with immutable KV and replay the measured PIM service."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

from admission import Allocation, HARDWARE, Hardware, NAMES, ROOT, SPECS, read_profiles
from paise.ablation_reviewer import packed_attention
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend
from prepared_dispatch import prepare


def load_module(name, file):
    path=Path(__file__).with_name(file)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Missing source {path}")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


frozen=load_module("replay_both_prefix","frozen-kv.py")
recovery=load_module("replay_full_gpt_helpers","resume-gpt.py")


class ModelBackend(StudyBackend):
    def load(self,name,layout):
        return [0]*6


class ReplayedPrefix(frozen.FrozenKVExecutor):
    """Execute FP16 physically packed arithmetic and model its service separately."""

    def __init__(self,*args,receipt,**kwargs):
        super().__init__(*args,**kwargs)
        self.receipt=receipt
        self.replayed_queries=0
        self.prepared_routes=None
        self.prepared_context=None

    def next_token(self,step,context):
        if self.prepared_routes is None:
            return super().next_token(step,context)
        if context!=self.prepared_context or not 0<=step<len(self.prepared_routes):
            raise ValueError("Prepared execution left its admitted shape")
        self.plan=self.prepared_routes[step]
        self.set_phase("decode",step)

    def _pim_attention(self,name,layer,values,query):
        self.note(name,layer,values.shape)
        layout=self.layouts[layer,name]
        active=query.shape[-1]
        source=query[:,:,0,:].reshape(layout.matrices,active)
        packed=layout.inputs(np.pad(source,((0,0),(0,layout.cols-active))))
        rows=values.shape[2] if name==NAMES["AS"] else None
        out=packed_attention(layout,packed,rows)
        for category,ticks in self.receipt[name].items():
            start=self.backend.now()
            self.backend.elapse(ticks)
            self.stats.record(name+".profile",category,layer,start,self.backend.now(),
                              timing_source="independent native PIM receipt")
        self.replayed_queries+=1
        return out.reshape(self.batch,self.spec.heads,1,-1)


def prepare_receipt(path):
    with path.open(newline="") as f:
        tape=list(csv.DictReader(f))
    if len(tape)!=4:
        raise ValueError("Expected two witnessed native observations for both operations")
    selected=("pim_compute","transfer","sync","fused_reduce","atu","dla")
    return {name:{k:max(int(row[k]) for row in tape if row["operator"]==op) for k in selected}
            for op,name in NAMES.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--prepared-plan",type=Path)
    args=ap.parse_args()
    cwd=Path(__file__).parent
    original=cwd/"gpt-b16-full"
    matched=json.loads((original/"inputs.json").read_text())
    ema=json.loads((original/"paper-ema/result.json").read_text())
    measured=json.loads((cwd/"frozen-kv-b16-c480.json").read_text())
    spec=SPECS["gpt2_small"]
    hw=Hardware(HARDWARE)
    batch,context,steps=16,480,32
    if measured["status"]!="passed" or measured["pim_checks"]!=6:
        raise ValueError("No verified native prefix receipt")
    config=json.loads(frozen.full.BASELINE.read_text())
    weights=GPT2Weights(ROOT/config["weights_dir"])
    rng=np.random.default_rng(matched["seed"])
    prompt=rng.integers(100,5000,size=(batch,context-1),dtype=np.int32)
    tokens=rng.integers(100,5000,size=(batch,steps),dtype=np.int32)
    if frozen.full.digest(tokens)!=matched["decode_input_sha256"]:
        raise ValueError("Decode input changed")
    if frozen.full.digest(prompt)!=matched["prompt_sha256"] or weights.sha256!=matched["weights_sha256"]:
        raise ValueError("Reference prompt or weights changed")
    args.output.mkdir(parents=True,exist_ok=False)
    model,cache=recovery.prepare(spec,weights,prompt)
    if frozen.full.digest(cache.k[...,:cache.length,:],cache.v[...,:cache.length,:])!=matched["prefix_cache_sha256"]:
        raise ValueError("Paired prefill state changed")

    prior=cwd/"native-gpt-holdout"
    layout=read_profiles(prior)[spec.name,batch,context][512]
    receipt_path=prior/"b16-c480-k512/native.csv"
    receipt=prepare_receipt(receipt_path)
    backend=ModelBackend(hw,ROOT)
    stats=Statistics(backend)
    exe=ReplayedPrefix(spec,hw,backend,stats,"paise",batch,context-1,"as_av",cache.capacity,
                       frontend="atu_forward",output_path="active",atu_parameters=config["atu_parameters"],
                       prefix_tokens=context-1,read_only=NAMES.values(),receipt=receipt,
                       prefix_profile={name:sum(receipt[name].values()) for name in NAMES.values()})
    model.exec=exe
    plan=Allocation(tuple(layout[op] for op in NAMES),(spec.layers,spec.layers))
    if plan.used_rows()>hw.pim["data_rows"]:
        raise ValueError("The immutable split cannot fit in PIM")
    exe.load_plan(plan,cache,context)
    host_admission=0
    constant_routes=False
    if args.prepared_plan is not None:
        started=time.thread_time_ns()
        exe.prepared_routes=prepare(exe,context,steps,receipt_path,args.prepared_plan)
        exe.prepared_context=context
        first=exe.prepared_routes[0]
        constant_routes=all(route is first for route in exe.prepared_routes)
        if constant_routes:
            exe.plan=first
        host_admission=time.thread_time_ns()-started
    native_init=measured["initialization_ticks"]*spec.layers
    charged=native_init-backend.now()
    if charged<0:
        raise ValueError("Replay would undercount PIM preparation")
    start=backend.now()
    backend.elapse(charged)
    stats.record("resident.preparation","transfer", -1,start,backend.now(),
                 timing_source="Measured setup minus already charged DLA and table preparation")
    stats.start=backend.now()
    controls=[]
    argmax=[]
    checked=[]
    with (args.output/"checkpoint.jsonl").open("x") as stream:
        for j in range(steps):
            # The original helper clears stats per token, so keep externally
            # the completed ledger, by restoring it after workload checks.
            previous=stats.events
            stats.events=[]
            logits,elapsed,start=recovery.advance(model,exe,cache,tokens,j,
                                                   install_routes=not constant_routes)
            work=exe.calls
            checked.extend(work)
            if any(e["name"].startswith(("kv.k.","kv.v.")) for e in stats.events):
                raise ValueError("A frozen mirror was written in full decode")
            controls.append(elapsed)
            picked=np.argmax(logits,axis=-1)[:,0].tolist()
            argmax.append(picked)
            for e in stats.events:
                e["index"]+=len(previous)
            stats.events=previous+stats.events
            record=dict(step=j,ticks=backend.now()-start,control_ns=elapsed,
                        argmax=picked,logits_sha256=frozen.full.digest(logits))
            stream.write(json.dumps(record,separators=(",",":"))+"\n")
            stream.flush()
            if j==0 or (j+1)%4==0:
                print(f"PREFIX_REPLAY {j+1}/{steps} ticks={backend.now()-stats.start}",flush=True)
    coverage=recovery.check_decode_workload(checked,spec,steps,context,batch)
    if len(coverage)!=steps or exe.split_counts!=Counter({"AS":steps*spec.layers,"AV":steps*spec.layers}):
        raise ValueError("Incomplete split graph")

    stats.end=backend.now()
    result=stats.finish(args.output)
    extra=float(host_admission+sum(controls))/1e9*hw.tick_hz
    base=ema["simulated_ticks"]+ema["initialization_ticks"]
    out=dict(scope="Complete 12-layer pretrained GPT-2 execution, PIM service replay from independent physical receipts",
             status="passed",batch=batch,output_tokens=steps*batch,context_start=context,
             context_end=context+steps-1,inputs_sha256=matched["decode_input_sha256"],
             candidate_device_ticks=result["simulated_ticks"],candidate_setup_ticks=native_init,
             original_graph_ticks=base,warm_speedup=ema["simulated_ticks"]/result["simulated_ticks"],
             cold_speedup=base/(result["simulated_ticks"]+native_init),
             cold_with_python_token_plan_estimate=base/(result["simulated_ticks"]+native_init+extra),
             recorded_token_plan_ns=sum(controls),host_admission_ns=host_admission,
             prepared_plan=args.prepared_plan is not None,constant_plan=constant_routes,
             argmax_matching=sum(a==b for x,y in
                zip(argmax,zip(*ema["argmax_sequences"],strict=True),strict=True) for a,b in zip(x,y,strict=True)),
             native_profile_scope=str(prior),replayed_pim_checks=dict(exe.split_counts))
    (args.output/"result.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()
