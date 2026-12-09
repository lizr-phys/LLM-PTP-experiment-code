"""gem5 workers for static-plan profiling and matched-prefix KV layout replay."""
import argparse,math
from pathlib import Path
import numpy as np
from .model import SPECS,KVCache
from .hardware import Hardware
from .backend import Gem5Backend
from .statistics import Statistics
from .experiment import PaiseExecutor
from .layout import Layout,ColumnSequentialLayout
from .layout_diagnostic import (BalancedKLayout,BalancedVLayout,valid_histogram,
                               update_histogram,imbalance)
from .motivation import read_json,dump_json,write_csv,events,sha

class AttentionProfileExecutor(PaiseExecutor):
    def geometry(self):
        s=self.spec;b=self.batch;c=self.hw.pim["channels"]
        return dict(attention_scores=Layout(b*s.heads,self.kv_capacity,s.head_dim,c,4),
                    attention_values=ColumnSequentialLayout(b*s.heads,s.head_dim,self.kv_capacity,c,1))

def profile(args,hw,backend,out):
    spec=SPECS[args.model]
    stats=Statistics(backend)
    ex=AttentionProfileExecutor(spec,hw,backend,stats,"paise",args.batch_size,
                               args.input_length,"auto",spec.max_sequence)
    ex.set_phase("profile")
    geometry=ex.geometry()
    required=spec.layers*sum(layout.span_rows for layout in geometry.values())
    if required>hw.pim["data_rows"]:
        raise ValueError("Attention candidates are not jointly capacity feasible")
    del geometry
    plan=ex.make_plan()
    dump_json(out/"profile.json",dict(model=spec.name,input_length=args.input_length,
        batch=args.batch_size,kv_capacity=spec.max_sequence,hardware=hw.data,
        static_plan=plan,profiles=list(ex.profile.values()),
        scope="Original static Algorithm1 applied only to AS/AV; FC excluded",
        both_candidates_jointly_capacity_feasible=True,required_rows=required,
        profile_is_before_offline_cost_labels=True,
        numerical_fixture="nonzero, independently checked by existing calibrate()",
        gpu_counterfactual="existing architectural resource model",
        elapsed_profile_ticks=backend.now(),
        source_sha256={name:sha(Path(args.root_dir)/name) for name in
                       ("src/paise/scheduler.py","src/paise/experiment.py","src/paise/motivation_worker.py")}))
    backend.dump_stats()

def replay_gpu(backend,stats,event):
    start=backend.now();backend.elapse(event["duration_ticks"])
    stats.record("replay."+event["name"],"gpu_compute",event["layer"],start,backend.now(),
                 provenance="unchanged-shape GPU event from source full decode")

def growth(args,hw,backend,out):
    from replay_pim_fp16 import PIMArithmeticReference
    source=Path(args.source_run);r=read_json(source/"result.json")
    if r["model"]["name"]!=args.model or r["hardware"]!=hw.data:
        raise ValueError("Source model/hardware do not match")
    spec=SPECS[args.model];batch=r["batch"]
    if batch!=args.batch_size:raise ValueError("Requested batch differs from actual source batch")
    layers=list(range(spec.layers)) if args.layers=="all" else sorted(set(int(v) for v in args.layers.split(",")))
    if not layers or min(layers)<0 or max(layers)>=spec.layers:raise ValueError("Invalid sampled layers")
    contexts=sorted(set(int(v) for v in args.contexts.split(",")) | set(range(r["input_length"],r["input_length"]+r["output_length"])))
    capture=read_json(source/"attention-capture.json")
    if any(context not in capture["contexts"] for context in contexts):
        raise ValueError("Requested context was not captured in the full model")
    inputs=np.load(source/"attention-inputs.npz");data=np.load(source/"numerical.npz")
    source_k=data["k"];source_v=data["v"]
    if max(contexts)>source_k.shape[-2]:raise ValueError("KV source prefix unavailable")
    source_events=[e for e in events(source) if e["phase"]=="decode" and e["token"]==0]
    if not source_events:raise ValueError("Missing real source decode events")
    full=layers==list(range(spec.layers))
    prefix=[e for e in source_events if e["layer"]==-1 and e["name"]=="embedding"]
    suffix=[e for e in source_events if e["layer"]==-1 and e["name"]!="embedding"]
    gpu_segments={}
    for layer in layers:
        es=[e for e in source_events if e["layer"]==layer]
        marker=next(e["index"] for e in es if e["name"]=="kv.canonical")
        marker=int(marker)
        candidates=[e for e in es if e["category"]=="gpu_compute" and
                    e["name"] not in ("attention_scale","softmax","attention_scores","attention_values")]
        gpu_segments[layer]=([e for e in candidates if int(e["index"])<marker],
                             [e for e in candidates if int(e["index"])>marker])
    stats=Statistics(backend);measurements=[];banks=[];outputs={};request_proofs=[]
    k_cls,v_cls=(Layout,ColumnSequentialLayout) if args.layout=="default" else (BalancedKLayout,BalancedVLayout)
    oracle=PIMArithmeticReference();oracle.phase="decode"
    continuous_start=None;previous_context=None
    for index,context in enumerate(contexts):
        continuation=(previous_context is not None and previous_context>=r["input_length"] and context==previous_context+1)
        if not continuation:
            backend.clear()
            ex=PaiseExecutor(spec,hw,backend,stats,"paise",batch,context,"as_av",r["pim_kv_capacity"])
            ex.plan={layer:dict(attention_scores="pim",attention_values="pim") if layer in layers else {}
                     for layer in range(spec.layers)}
            ex.layout_types=dict(attention_scores=k_cls,attention_values=v_cls)
            ex.layout_specs=dict(attention_scores=(batch*spec.heads,ex.kv_capacity,spec.head_dim,hw.pim["channels"],4),
                                attention_values=(batch*spec.heads,spec.head_dim,ex.kv_capacity,hw.pim["channels"],1))
            cache=KVCache(spec,batch,source_k.shape[-2])
            cache.k[...,:context-1,:]=source_k[...,:context-1,:]
            cache.v[...,:context-1,:]=source_v[...,:context-1,:]
            cache.length=context-1
            before_init=backend.now();ex.initialize(None,cache);initialization=backend.now()-before_init
            # Both alternative processes begin each diagnostic from the SAME absolute
            # clock boundary after many refreshes. The gap is an experimental reset,
            # excluded from all token/operation metrics, never an invented latency.
            target=(index+1)*hw.tick_hz*args.alignment_ms//1000
            if backend.now()>=target:raise ValueError("Diagnostic alignment slot exhausted")
            backend.elapse(target-backend.now())
        if continuation:initialization=0
        if context==r["input_length"]:continuous_start=backend.now()
        ex.set_phase("decode",index);begin=backend.now();event_begin=len(stats.events)
        if full:
            for event in prefix:replay_gpu(backend,stats,event)
        for layer in layers:
            before,after=gpu_segments[layer]
            for event in before:replay_gpu(backend,stats,event)
            k=source_k[layer,:,:,context-1:context,:]
            v=source_v[layer,:,:,context-1:context,:]
            pastk,pastv=cache.write(layer,k,v,context-1)
            ex.kv_update(layer,k,v,context-1,cache)
            q=inputs[f"q_s{context}_l{layer}"]
            prob=inputs[f"p_s{context}_l{layer}"]
            got_scores=ex.scores(layer,pastk,q)
            for name in ("attention_scale","softmax"):
                cost=hw.elementwise(name,batch*spec.heads*context,batch*spec.heads,context)
                stats.gpu(name,"gpu_compute",layer,cost)
            got_values=ex.values(layer,pastv,prob)
            expected_scores=oracle.scores(layer,pastk,q)
            expected_values=oracle.values(layer,pastv,prob)
            if not np.array_equal(got_scores.view(np.uint16),expected_scores.view(np.uint16)):
                raise RuntimeError("K snapshot PIM arithmetic differs from independent FP16 reference")
            if not np.array_equal(got_values.view(np.uint16),expected_values.view(np.uint16)):
                raise RuntimeError("V snapshot PIM arithmetic differs from independent FP16 reference")
            for request in range(batch):
                arrays={"new_k":k[request],"new_v":v[request],"q":q[request],"prob":prob[request]}
                nonzero={name:int(np.count_nonzero(value)) for name,value in arrays.items()}
                if not all(nonzero.values()):raise RuntimeError("A source request has zero/absent operands")
                written=(np.array_equal(cache.k[layer,request,:,context-1:context,:],k[request]) and
                         np.array_equal(cache.v[layer,request,:,context-1:context,:],v[request]))
                if not written:raise RuntimeError("Request KV append missing")
                request_proofs.append(dict(context_length=context,layout=args.layout,batch=batch,
                    layer=layer,request=request,canonical_kv_written=written,
                    independent_as_bitwise=True,independent_av_bitwise=True,
                    new_k_nonzero=nonzero["new_k"],new_v_nonzero=nonzero["new_v"],
                    q_nonzero=nonzero["q"],prob_nonzero=nonzero["prob"],
                    q_shape=str(list(q[request].shape)),prob_shape=str(list(prob[request].shape))))
            outputs[f"as_s{context}_l{layer}"]=got_scores
            outputs[f"av_s{context}_l{layer}"]=got_values
            for event in after:replay_gpu(backend,stats,event)
        cache.length=context
        if full:
            for event in suffix:replay_gpu(backend,stats,event)
        selected=stats.events[event_begin:]
        elapsed=backend.now()-begin
        if sum(e["category"]=="pim_compute" for e in selected)!=2*len(layers):
            raise RuntimeError("Matched-prefix replay did not execute both real PIM kernels per sampled layer")
        if sum(e["duration_ticks"] for e in selected)!=elapsed:
            raise RuntimeError("Replay intervals are not a complete exclusive timeline")
        service=sum(e["duration_ticks"] for e in selected if e["category"] in ("transfer","pim_compute","sync"))
        kernel=sum(e["duration_ticks"] for e in selected if e["category"]=="pim_compute")
        adaptation=sum(e["duration_ticks"] for e in selected if e["category"]=="dla")
        canonical=sum(e["duration_ticks"] for e in selected if e["name"]=="kv.canonical")
        fixed_gpu=sum(e["duration_ticks"] for e in selected if e["category"]=="gpu_compute")
        standalone=sum(e["duration_ticks"] for e in selected if e["category"]=="dla" and
            (e["name"].endswith(".input") or e["name"].endswith(".index")))
        reduction=sum(e["duration_ticks"] for e in selected if e["category"]=="dla" and e["name"].endswith(".output"))
        merge=sum(e["duration_ticks"] for e in selected if e["category"]=="dla" and e["name"].endswith(".merge"))
        measurements.append(dict(context_length=context,layout=args.layout,batch=batch,sampled_layers=len(layers),
            layout_source="PAISE-paper" if args.layout=="default" else "project-diagnostic-reference",
            standalone_prepare_ticks=standalone,output_reduction_ticks=reduction,kv_merge_ticks=merge,
            transfer_ticks=sum(e["duration_ticks"] for e in selected if e["category"]=="transfer"),
            synchronization_ticks=sum(e["duration_ticks"] for e in selected if e["category"]=="sync"),
            kv_update_transfer_ticks=sum(e["duration_ticks"] for e in selected if e["category"]=="transfer" and e["name"].startswith("kv.")),
            transfer_read_bytes=sum(e.get("read_bytes",0) for e in selected),
            transfer_write_bytes=sum(e.get("write_bytes",0) for e in selected),
            full_layer_trace=full,trace_conditioned_token_ticks=elapsed if full else None,
            sampled_replay_ticks=elapsed,pim_service_ticks=service,pim_kernel_ticks=kernel,
            gpu_adaptation_ticks=adaptation,canonical_kv_ticks=canonical,
            other_gpu_ticks=fixed_gpu,initialization_ticks_excluded=initialization,
            start_tick=begin,end_tick=backend.now(),tick_hz=hw.tick_hz,
            causal_source_phase=capture["phase_by_context"][str(context)],
            independent_fp16_bitwise_passed=True,continuous_decode_member=context>=r["input_length"],
            source_decode_token=context-r["input_length"] if context>=r["input_length"] else None,
            continuous_decode_elapsed_ticks=backend.now()-continuous_start if context>=r["input_length"] else None))
        previous_context=context
        # Channel/bank addresses are identical across layers except row base.
        # Aggregate exact placement and update TARGET counts; do not call them
        # measured busy cycles or waiting-time counters.
        sample_layer=layers[0]
        for operator,kind,values in (("attention_scores","k",source_k[sample_layer,:,:,context-1,:].reshape(-1,spec.head_dim)),
                                     ("attention_values","v",source_v[sample_layer,:,:,context-1,:].reshape(-1,spec.head_dim))):
            layout=ex.layouts[(sample_layer,operator)]
            hist=valid_histogram(layout,kind,context)*len(layers)
            words,masks,_=(layout.k_update(context-1,values) if kind=="k" else layout.v_update(context-1,values))
            updates=update_histogram(layout,words,masks)*len(layers)
            dense=layout.physical_bytes//(layout.channels*16)*len(layers)
            for bank_id in range(hist.size):
                banks.append(dict(context_length=context,kind=kind,channel=bank_id//16,bank=bank_id%16,
                    valid_kv_bytes=int(hist[bank_id]),kv_update_transaction_targets=int(updates[bank_id]),
                    dense_reserved_weight_bytes_per_kernel=dense,
                    metric_kind="exact address-derived counts, not measured busy/wait cycles"))
            measurements[-1][kind+"_valid_byte_imbalance"]=imbalance(hist)
            measurements[-1][kind+"_active_banks"]=int(np.count_nonzero(hist))
            measurements[-1][kind+"_valid_kv_bytes"]=int(hist.sum())
            measurements[-1][kind+"_update_target_imbalance"]=imbalance(updates)
        print("M3_CHECKPOINT",args.layout,context,"ticks",elapsed,"PIM",service,flush=True)
    write_csv(out/"request-proof.csv",request_proofs)
    write_csv(out/"checkpoints.csv",measurements);write_csv(out/"banks.csv",banks)
    write_csv(out/"operators.csv",stats.events);np.savez(out/"numerical.npz",**outputs)
    dump_json(out/"result.json",dict(status="passed",task="layout_growth",model=spec.name,
        hardware=hw.data,layout=args.layout,batch=batch,contexts=contexts,sampled_layers=layers,
        layout_source="PAISE-paper" if args.layout=="default" else "project-diagnostic-reference",
        all_requests_nonzero_and_updated=True,request_proof_rows=len(request_proofs),
        full_layer_trace=full,autoregressive_generation_reexecuted=False,
        scope="matched causal-prefix trace replay, with actual PIM KV updates/GEMV and resource-timed GPU gaps",
        original_full_model_run=str(source),source_result_sha256=sha(source/"result.json"),
        source_capture_sha256=sha(source/"attention-inputs.npz"),
        source_numerical_sha256=sha(source/"numerical.npz"),
        clock_alignment_gap_excluded=True,initialization_reported_separately=True,
        diagnostic_alignment_ms=args.alignment_ms,
        source_kind=r.get("source_kind","physical_full_model"),
        source_full_physical_model_executed=r.get("physical_full_model_executed",True),
        real_online_migration=False,continuous_growth_elapsed_time_available=full,
        continuous_source_decode_tokens=r["output_length"],
        bank_metrics="address-derived placement/update counts; bank busy and queue wait are not claimed",
        dense_kernel_policy="unchanged full reservation, including inactive padding",
        independent_fp16_bitwise_passed=True,measurements=measurements))
    backend.dump_stats()

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["profile","growth"],required=True)
    p.add_argument("--model",choices=SPECS,required=True);p.add_argument("--hardware",required=True)
    p.add_argument("--root-dir",required=True);p.add_argument("--output-dir",required=True)
    p.add_argument("--input-length",type=int,default=128);p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--source-run");p.add_argument("--layout",choices=["default","balanced"],default="default")
    p.add_argument("--contexts",default="32,64,128");p.add_argument("--layers",default="all")
    p.add_argument("--alignment-ms",type=int,default=10,
                   help="Excluded diagnostic reset boundary in milliseconds; not hardware latency")
    args=p.parse_args(argv)
    if args.alignment_ms<=0:p.error("--alignment-ms must be positive")
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    hw=Hardware(args.hardware);backend=Gem5Backend(hw,args.root_dir,enable_pim=True)
    if args.task=="profile":profile(args,hw,backend,out)
    else:
        if not args.source_run:raise ValueError("growth requires an actual full-model source run")
        growth(args,hw,backend,out)
