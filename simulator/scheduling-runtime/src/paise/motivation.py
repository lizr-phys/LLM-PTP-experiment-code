"""Shared measurements for M1 overhead and M2 placement diagnostics.

No hardware latency is invented here: durations come from exclusive recorded
intervals, GPU counterfactuals from the existing resource model, PIM from runs.
"""
import csv, hashlib, json, math
from pathlib import Path
from collections import defaultdict
from .hardware import Hardware

def read_json(path):
    return json.loads(Path(path).read_text())

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()

def dump_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")

def write_csv(path,rows):
    if not rows:
        Path(path).write_text("")
        return
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)

def events(run):
    with (Path(run)/"operators.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        for field in ("token","layer","start_tick","end_tick","duration_ticks"):
            row[field]=int(row[field])
    return rows

def semantic_kind(event):
    if event["category"]!="dla":return "other"
    name=event["name"]
    if name.endswith(".output"):return "fused_output_reduction_layout"
    if name.endswith(".merge"):return "fused_masked_update"
    if name.endswith(".index"):return "kv_index_layout"
    if name.endswith(".input"):return "input_layout"
    if name.endswith(".initial_dla"):return "initial_layout"
    return "unclassified_dla"

def m1_measure(run):
    run=Path(run);result=read_json(run/"result.json")
    es=events(run);decode=[e for e in es if e["phase"]=="decode"]
    total=int(result["timing"]["simulated_ticks"])
    if sum(e["duration_ticks"] for e in decode)!=total:
        raise ValueError("Exclusive decoding intervals do not equal E2E")
    buckets=defaultdict(int)
    for event in decode:
        if event["category"]=="dla":buckets[semantic_kind(event)]+=event["duration_ticks"]
    if buckets.get("unclassified_dla",0):
        raise ValueError("Unclassified DLA must be explained before analysis")
    broad=sum(buckets.values())
    # The fused kernels contain useful arithmetic and address/memory work.
    # We report them intact; ALU and HBM stalls overlap inside the SIMT engine.
    pure=buckets["input_layout"]+buckets["kv_index_layout"]
    hz=result["timing"]["tick_hz"]
    summary=dict(model=result["model"]["name"],mode=result["mode"],
        input_length=result["input_length"],output_length=result["output_length"],
        batch=result["batch"],hardware=result["hardware"]["name"],
        offload_policy=result["offload_policy"],pim_kv_capacity=result["pim_kv_capacity"],
        data_kind=result["data_kind"],decode_ms=total/hz*1000,
        broad_gpu_adaptation_ms=broad/hz*1000,
        broad_gpu_adaptation_fraction=broad/total,
        standalone_layout_ms=pure/hz*1000,standalone_layout_fraction=pure/total,
        fused_output_ms=buckets["fused_output_reduction_layout"]/hz*1000,
        fused_masked_update_ms=buckets["fused_masked_update"]/hz*1000,
        pure_layout_total_identifiable=False,
        definition="standalone layout plus separately reported fused arithmetic/layout kernels; no arbitrary attribution inside fused kernels",
        source_run=str(run),result_sha256=sha(run/"result.json"),
        operators_sha256=sha(run/"operators.csv"))
    token_rows=[]
    for token in sorted({e["token"] for e in decode}):
        selected=[e for e in decode if e["token"]==token]
        duration=sum(e["duration_ticks"] for e in selected)
        row=dict(token=token,context_length=result["input_length"]+token,
                 total_ms=duration/hz*1000)
        for key in ("input_layout","kv_index_layout","fused_output_reduction_layout","fused_masked_update"):
            row[key+"_ms"]=sum(e["duration_ticks"] for e in selected if semantic_kind(e)==key)/hz*1000
        row["broad_gpu_adaptation_fraction"]=sum(e["duration_ticks"] for e in selected if e["category"]=="dla")/duration
        token_rows.append(row)
    return summary,token_rows,[dict(e,semantic_kind=semantic_kind(e)) for e in es]

def attention_gpu_ticks(hw,spec,batch,context,operator):
    heads,dim=spec["heads"],spec["hidden"]//spec["heads"]
    if operator=="attention_scores":
        return hw.cost(batch*heads*(context*dim+dim)*2,batch*heads*context*2,
                       3*batch*heads*context*dim,math.ceil(batch*heads*context/4)).upper_ticks
    return hw.cost(batch*heads*(context*dim+context)*2,batch*heads*dim*2,
                   3*batch*heads*context*dim,math.ceil(batch*heads*dim/4)).upper_ticks

def error_label(chosen,gpu,pim,epsilon):
    if chosen not in ("gpu","pim") or min(gpu,pim)<0 or not math.isfinite(gpu+pim):
        raise ValueError("Invalid placement or cost")
    selected=gpu if chosen=="gpu" else pim
    best=min(gpu,pim)
    return dict(wrong=selected>(1+epsilon)*best,
                regret_ticks=selected-best,
                direction=("gpu_should_be_pim" if chosen=="gpu" else "pim_should_be_gpu")
                if selected>(1+epsilon)*best else "no_material_error")

def m2_audit(run,profile,hardware_path,epsilon=0.05):
    run=Path(run);r=read_json(run/"result.json");es=events(run)
    if r["mode"]!="paise" or r["offload_policy"]!="as_av":
        raise ValueError("Use a measured fixed AS+AV run to observe both PIM candidates")
    if profile["model"]!=r["model"]["name"] or profile["input_length"]!=r["input_length"] or profile["batch"]!=r["batch"]:
        raise ValueError("Profile/workload mismatch")
    hw=Hardware(hardware_path)
    if profile["hardware"]!=hw.data or r["hardware"]!=hw.data:
        raise ValueError("Profile/replay must use identical hardware parameters")
    if profile["kv_capacity"]!=r["pim_kv_capacity"]:raise ValueError("KV reservation mismatch")
    if not profile.get("both_candidates_jointly_capacity_feasible"):
        raise ValueError("Audit requires both candidate resources to be feasible")
    m1_measure(run)  # independent ledger consistency check before cost labels
    plan=profile["static_plan"];horizon=plan["horizon"]
    if horizon<=0:raise ValueError("Nonpositive planning horizon")
    layers=r["model"]["layers"];steps=r["output_length"]
    coefficients={row["operator"]:row for row in plan["coefficients"]}
    decisions=[];plan_rows=[]
    for layer in range(layers):
        for operator,prefix,kind in (("attention_scores","as","k"),("attention_values","av","v")):
            chosen=plan["plan"][str(layer)][operator]
            init_events=[e for e in es if e["phase"]=="initialization" and e["layer"]==layer and
                (e["name"]==operator+".initial_dla" or e["name"].startswith(operator+".initial_store."))]
            init=sum(e["duration_ticks"] for e in init_events)
            if not init_events:raise ValueError("Missing measured initialization")
            cg_sum=cp_sum=0
            for token in range(steps):
                selected=[e for e in es if e["phase"]=="decode" and e["token"]==token and e["layer"]==layer and
                    (e["name"].startswith(prefix+".") or e["name"].startswith("kv."+kind+"."))]
                if not any(e["category"]=="pim_compute" for e in selected):
                    raise ValueError("Missing observed PIM execution")
                cp=sum(e["duration_ticks"] for e in selected)
                cg=attention_gpu_ticks(hw,r["model"],r["batch"],r["input_length"]+token,operator)
                cg_sum+=cg;cp_sum+=cp
                primary_cp=cp+init/horizon
                label=error_label(chosen,cg,primary_cp,epsilon)
                raw=error_label(chosen,cg,primary_cp,0)
                decisions.append(dict(token=token,context_length=r["input_length"]+token,
                    layer=layer,operator=operator,chosen=chosen,gpu_ticks=cg,
                    pim_runtime_ticks=cp,initialization_ticks=init,planning_horizon=horizon,
                    pim_amortized_ticks=primary_cp,epsilon=epsilon,**label,
                    raw_wrong=raw["wrong"],resident_runtime_wrong=error_label(chosen,cg,cp,epsilon)["wrong"],
                    actual_steps_amortized_wrong=error_label(chosen,cg,cp+init/steps,epsilon)["wrong"],
                    capacity_exclusion=False,source="GPU resource counterfactual + measured PIM intervals"))
            actual_pim=cp_sum+init
            plan_rows.append(dict(layer=layer,operator=operator,chosen=chosen,
                gpu_window_ticks=cg_sum,pim_window_ticks=actual_pim,observed_steps=steps,
                static_horizon=horizon,**error_label(chosen,cg_sum,actual_pim,epsilon)))
    count=len(decisions)
    summary=dict(model=r["model"]["name"],hardware=hw.data["name"],input_length=r["input_length"],
        output_length=steps,eligible_execution_count=count,
        material_wrong_count=sum(d["wrong"] for d in decisions),
        material_wrong_rate=sum(d["wrong"] for d in decisions)/count,
        raw_wrong_rate=sum(d["raw_wrong"] for d in decisions)/count,
        actual_window_wrong_plan_entries=sum(d["wrong"] for d in plan_rows),
        plan_entry_count=len(plan_rows),scope="AS/AV only, both-resource-feasible candidates",
        static_plan_generated_once=True,counterfactual_is_offline=True,feedback_scheduler=False,
        pim_runtime_includes="input/output DLA, KV extra update, physical transfers, sync and kernel",
        primary_cost="runtime plus initialization amortized over the ORIGINAL static planning horizon",
        actual_window_cost="observed steps plus initialization; separately reports horizon mismatch",
        local_regret_is_achievable_e2e_gain=False,
        chosen_gpu_count=sum(d["chosen"]=="gpu" for d in decisions),
        chosen_pim_count=sum(d["chosen"]=="pim" for d in decisions),
        sample_count_is_executions_not_independent_rescheduling=True,
        source_run=str(run),result_sha256=sha(run/"result.json"),operators_sha256=sha(run/"operators.csv"))
    return summary,decisions,plan_rows

def onset(rows,threshold=0.05,consecutive=3):
    if threshold<0 or consecutive<=0:raise ValueError("Invalid onset definition")
    streak=[]
    for row in sorted(rows,key=lambda r:r["context_length"]):
        if row["slowdown"]>=threshold:
            streak.append(row)
            if len(streak)>=consecutive:
                start=streak[-consecutive]
                return dict(observed=True,first_sampled_context=start["context_length"],
                    confirmed_at_context=row["context_length"],threshold=threshold,
                    consecutive_checkpoints=consecutive,continuous_token_onset_known=False)
        else:streak=[]
    return dict(observed=False,observed_through_context=max((r["context_length"] for r in rows),default=None),
        threshold=threshold,consecutive_checkpoints=consecutive,
        interpretation="not observed within this sampled range; not zero onset")
