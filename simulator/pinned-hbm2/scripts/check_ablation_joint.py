#!/usr/bin/env python3
"""Validate four actual joint-prototype groups without upgrading paper claims."""
import argparse,csv,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def arrays_equal(a,b):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        return {k:x[k].shape==y[k].shape and x[k].dtype==y[k].dtype and x[k].tobytes()==y[k].tobytes()
                for k in ("prompt","tokens","logits","hidden","k","v")}
def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args()
    study=Path(a.study);d=study/"joint-01";state=read(study/"joint-01-controller.json")
    assert state["status"]=="completed_joint-01" and len(state["jobs"])==4
    plan=read(d/"plan.json");cases={};events={};parts={};rows=[]
    for arm in plan["arms"]:
        out=d/"cases"/arm["id"];r=read(out/"result.json")
        receipt=next(j for j in state["jobs"] if j["label"]=="joint-01-"+arm["id"])
        assert receipt["exit_code"]==0 and not receipt["termination_reason"]
        for path,h in receipt["artifact_sha256"].items():assert sha(path)==h
        assert r["arm"]==arm and r["decisions"]=={"gpu":384}
        assert r["checks"]["gpu_functional"]==384 and r["checks"]["kv_masked_and_logical"]==384
        assert len(r["workload"])==16 and all(w["complete"] for w in r["workload"])
        snapshots=r["C_fixture"]["physical_snapshots"]
        assert all(v["whole_active_image_bitwise"] for v in snapshots)
        assert r["C_fixture"]["completed_migrations"]==int(arm["C"])
        if arm["C"]:
            assert max(v["shadow_prefix_verified_words"] for v in snapshots)==512
            w=r["C_incremental_work"]
            assert w["migration_read_bytes"]==w["migration_write_bytes"]==16384
            assert w["mirror_write_bytes"]==3584 and w["table_switches"]==1 and w["sram_lookups"]==23
        with (out/"operators.csv").open() as f:es=[e for e in csv.DictReader(f) if e["phase"]=="decode"]
        cursor=r["timing"]["start_tick"];counter=Counter()
        for e in es:
            assert int(e["start_tick"])==cursor;cursor=int(e["end_tick"])
            counter[e["category"]]+=int(e["duration_ticks"])
        assert cursor==r["timing"]["end_tick"] and sum(counter.values())==r["timing"]["simulated_ticks"]
        sampler=[e for e in es if e["name"]=="argmax"]
        assert len(sampler)==16 and all(int(e["write_bytes"])==8 for e in sampler)
        with (out/"decisions.csv").open() as f:
            decisions=list(csv.DictReader(f))
        assert len(decisions)==384 and all(e["resource"]=="gpu" and float(e["eta_after"])==1 and int(e["observations"])==0 for e in decisions)
        cases[arm["id"]]=r;events[arm["id"]]=es;parts[arm["id"]]=counter
    full=cases["full_proto"];baseline=d/"cases/full_proto/numerical.npz";eq={}
    for name,r in cases.items():
        for key in ("model","batch","input_length","output_length","seed","precision","hardware","weights_sha256","pim_kv_capacity","capacity"):
            assert r[key]==full[key],"control drift "+key
        eq[name]=arrays_equal(baseline,d/"cases"/name/"numerical.npz");assert all(eq[name].values())
        T=r["timing"]["simulated_seconds"];hz=r["hardware"]["tick_hz"]
        rows.append(dict(group=name,A=r["arm"]["A"],B=r["arm"]["B"],C=r["arm"]["C"],
            decode_device_ms=T*1000,mean_step_ms=T*1000/16,amortized_token_ms=T*1000/16,
            throughput_tokens_s=16/T,initialization_ms=r["initialization_ticks"]/hz*1000,
            prefill_ms=r["prefill_ticks"]/hz*1000,init_plus_decode_ms=(r["initialization_ticks"]+r["timing"]["simulated_ticks"])/hz*1000,
            GPU_attention_calls=384,PIM_attention_calls=0,feedback_observations=0,
            C_incremental_us=sum(r["C_incremental_ticks"].values())/hz*1e6,
            disable_latency_change_percent=(T/full["timing"]["simulated_seconds"]-1)*100,
            **{k+"_ms":parts[name][k]/hz*1000 for k in ("gpu_compute","kv_update","atu","dla","fused_merge","transfer","sync","scheduler","remap_build","remap_sync","migration","shadow_update")}))
    old=ROOT/"results/ablation-pilot-20261104/cases/b1-AB/numerical.npz"
    oldeq=arrays_equal(baseline,old);assert all(oldeq.values())
    def signature(name):
        return [tuple(e.get(k,"") for k in ("name","token","layer","category","duration_ticks","read_bytes","write_bytes"))
                for e in events[name] if e["category"] not in ("remap_build","remap_sync","migration","shadow_update")]
    assert signature("full_proto")==signature("minus_C")
    delta=full["timing"]["simulated_ticks"]-cases["minus_C"]["timing"]["simulated_ticks"]
    assert delta==sum(full["C_incremental_ticks"].values())
    assert cases["minus_B"]["timing"]["simulated_ticks"]==full["timing"]["simulated_ticks"]
    sw=[e for e in events["minus_A"] if e["name"]=="software.active_KV_mapping"]
    assert len(sw)==16 and all(int(e["duration_ticks"])>0 for e in sw)
    analysis=d/"analysis";analysis.mkdir(exist_ok=False)
    with (analysis/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(status="passed_four_prototype_leave_one_out_groups",rows=rows,bitwise_all_groups=eq,
        bitwise_against_previous_independent_cached_qualified_GPU_run=oldeq,
        capacity_controls_equal=True,software_replacement_retains_C_and_is_priced=True,
        C_cost_closure_ticks=delta,B_effect_identified_at_this_point=False,
        contribution_scope="Conditional prototype effects only, not separated all interactions; short context has no PIM/feedback activation",
        formal_paper_three_mechanism_completed=False,paper_C_layout=False,paper_B_rule_selected=False,
        scientific_limits=["A is an ingress/KV preparation resource prototype, not a complete native ATU",
        "B uses existing R2C2 per-call prototype; manuscript alternatives remain explicit",
        "C is a forced channel/bank-preserving memory fixture; not the user's formal M3 layout",
        "Mapped-PIM feedback/cost integration outside the all-GPU point is guarded unsupported",
        "Historical PIM service lookup does not simulate all changed row/queue states",
        "Old independent dense failure remains retained; independent incremental arithmetic contract matches all arrays"],
        source_sha256=sha(__file__),artifacts={str(d/"cases"/n/"result.json"):sha(d/"cases"/n/"result.json") for n in cases})
    (analysis/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"rows":rows}))
    return 0
if __name__=="__main__":raise SystemExit(main())
