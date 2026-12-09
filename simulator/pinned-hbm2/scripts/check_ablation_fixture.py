#!/usr/bin/env python3
"""Reconstruct matched C-only contrasts from raw events and real exit receipts."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CATEGORIES={"remap_sync","remap_build","migration","shadow_update"}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+"\n")
def equivalent(a,b):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        return {k:bool(x[k].shape==y[k].shape and x[k].dtype==y[k].dtype and x[k].tobytes()==y[k].tobytes())
                for k in ("prompt","tokens","logits","hidden","k","v")}
def check(directory,study):
    result=read(directory/"result.json");parts=Counter();common=[];cursor=result["timing"]["start_tick"]
    with (directory/"operators.csv").open() as f:events=[e for e in csv.DictReader(f) if e["phase"]=="decode"]
    sampler=[]
    for e in events:
        assert int(e["start_tick"])==cursor;cursor=int(e["end_tick"])
        parts[e["category"]]+=int(e["duration_ticks"])
        if e["category"] not in CATEGORIES:
            common.append(tuple(e.get(k,"") for k in ("name","category","layer","token","duration_ticks","read_bytes","write_bytes")))
        if e["name"]=="argmax":sampler.append(e)
    assert cursor==result["timing"]["end_tick"] and sum(parts.values())==result["timing"]["simulated_ticks"]
    assert len(sampler)==result["output_length"]
    assert all(int(e["write_bytes"])==result["batch"]*8 for e in sampler)
    assert result["checks"]["kv_masked_and_logical"]==384
    assert result["checks"]["mapped_V_consumed_by_PIM"]==16
    assert result["checks"]["logical_pim_arithmetic"]==384
    assert result["checks"]["constructed_input_buffers"]==384
    assert result["decisions"]=={"pim":384}
    receipts=[]
    for p in study.glob("*-execution.json"):
        v=read(p)
        if str(directory) in v.get("command",[]) and v.get("exit_code")==0 and "artifact_sha256" in v:
            assert v["artifact_sha256"][str(directory/"result.json")]==sha(directory/"result.json")
            receipts.append(str(p))
    assert len(receipts)==1,"missing unique successful execution receipt"
    return result,parts,common,receipts[0]
def main():
    p=argparse.ArgumentParser();p.add_argument("--on",required=True);p.add_argument("--off",required=True)
    p.add_argument("--study",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    on=Path(a.on).resolve();off=Path(a.off).resolve();study=Path(a.study).resolve();out=Path(a.output).resolve()
    x,px,cx,rx=check(on,study);y,py,cy,ry=check(off,study)
    for key in ("model","batch","input_length","output_length","precision","seed","weights_sha256",
                "hardware","pim_kv_capacity","capacity","prefill_ticks","initialization_ticks"):
        assert x[key]==y[key],"control mismatch: "+key
    assert cx==cy,"a necessary common operation changed"
    assert x["arm"]["A"]==y["arm"]["A"] and x["arm"]["B"]==y["arm"]["B"]==False
    assert x["arm"]["C"] and not y["arm"]["C"]
    assert x["C_fixture"]["completed_migrations"]==1 and y["C_fixture"]["completed_migrations"]==0
    assert all(v["whole_active_image_bitwise"] for z in (x,y) for v in z["C_fixture"]["physical_snapshots"])
    assert max(v["shadow_prefix_verified_words"] for v in x["C_fixture"]["physical_snapshots"])==512
    assert [v["generation"] for v in x["C_fixture"]["reads"]]==[0]*10+[1]*6
    assert all(v["generation"]==0 for v in y["C_fixture"]["reads"])
    work=x["C_incremental_work"]
    assert work["migration_read_bytes"]==work["migration_write_bytes"]==16384
    assert work["mirror_write_bytes"]==3584 and work["mirror_predicate_words"]==5376
    assert work["table_switches"]==1
    assert not y["C_incremental_ticks"] and not y["C_incremental_work"]
    delta=x["timing"]["simulated_ticks"]-y["timing"]["simulated_ticks"]
    assert delta==sum(x["C_incremental_ticks"].values())==sum(px[c] for c in CATEGORIES)
    eq=equivalent(on/"numerical.npz",off/"numerical.npz");assert all(eq.values())
    previous=ROOT/"results/ablation-pilot-20261104/fixed-pim-diagnostic/cases/fixed_A/numerical.npz"
    oldeq=equivalent(on/"numerical.npz",previous);assert all(oldeq.values())
    out.mkdir(exist_ok=False,parents=True)
    rows=[]
    hz=x["hardware"]["tick_hz"]
    for label,v,parts in (("C_off",y,py),("C_on",x,px)):
        T=v["timing"]["simulated_ticks"]/hz
        rows.append(dict(arm=label,batch=v["batch"],decode_device_ms=T*1000,
            mean_step_ms=T*1000/v["output_length"],amortized_token_ms=T*1000/(v["batch"]*v["output_length"]),
            throughput_tokens_s=v["batch"]*v["output_length"]/T,
            incremental_C_us=sum(v["C_incremental_ticks"].values())/hz*1e6,
            remap_build_us=parts["remap_build"]/hz*1e6,migration_us=parts["migration"]/hz*1e6,
            shadow_update_us=parts["shadow_update"]/hz*1e6,remap_sync_us=parts["remap_sync"]/hz*1e6))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(status="passed_exploratory_C_fixture",rows=rows,conditional_C_latency_change_percent=delta/y["timing"]["simulated_ticks"]*100,
        C_cost_closure_ticks=delta,bitwise_across_pair=eq,bitwise_against_previous_fixed_PIM=oldeq,
        controls_equal=True,common_device_events_equal=True,sampler_count_per_arm=16,
        active_before_switch_reads=10,active_after_switch_reads=6,C_work=work,
        interpretation="Migration-only channel/bank-preserving fixture; overhead/consistency evidence, not bank-balancing benefit",
        overlap="serialized; verified synchronous quiescence; no invisible migration",
        formal_three_mechanism_completed=False,paper_C_layout=False,
        receipts=[rx,ry],source_sha256=sha(__file__),
        artifacts={str(p):sha(p) for p in (on/"result.json",off/"result.json",on/"numerical.npz",off/"numerical.npz",previous)})
    write(out/"validation.json",result);print(json.dumps({"status":result["status"],"rows":rows,"C_delta_ticks":delta}))
    return 0
if __name__=="__main__":raise SystemExit(main())
