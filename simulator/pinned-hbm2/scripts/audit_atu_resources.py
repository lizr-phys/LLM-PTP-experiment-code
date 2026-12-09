#!/usr/bin/env python3
"""Reconstruct A work exactly, then report labelled architectural sensitivity.

These are resource-model re-estimates on unchanged physical work and locked
placements, not new measurements or a claim of an implemented wider ATU.
"""
import argparse,csv,hashlib,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src")]
from paise.ablation_pilot import AtuIngress
from paise.layout import Layout,ColumnSequentialLayout
from paise.hardware import Hardware
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
class CapturedIngress(AtuIngress):
    def cost(self,source_bytes,clear_bytes,scatter_lanes,metadata_bytes,lookups):
        self.request=dict(source_bytes=int(source_bytes),clear_bytes=int(clear_bytes),
            scatter_lanes=int(scatter_lanes),metadata_bytes=int(metadata_bytes),lookups=int(lookups))
        return super().cost(**self.request)
def main():
    p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();plan=read(a.plan);out=Path(a.output);out.mkdir(exist_ok=False)
    for path,h in plan["artifact_sha256"].items():
        assert sha(path)==h,"source changed"
    hw=Hardware(ROOT/plan["hardware"]);rows=[];limits=[];requests=[];checks=[]
    for point in plan["points"]:
        on=Path(point["A_case"]);off=Path(point["software_case"])
        x=read(on/"result.json");y=read(off/"result.json")
        for key in ("batch","model","input_length","output_length","seed","precision","hardware","weights_sha256","pim_kv_capacity"):
            assert x[key]==y[key],"control mismatch"
        assert x["decisions"]==y["decisions"]
        eo=[e for e in csvread(on/"operators.csv") if e["phase"]=="decode"]
        es=[e for e in csvread(off/"operators.csv") if e["phase"]=="decode"]
        def common(es):
            return [tuple(e.get(k,"") for k in ("name","token","layer","duration_ticks","read_bytes","write_bytes"))
                    for e in es if e["category"] not in ("atu","dla")]
        assert common(eo)==common(es),"necessary work differs"
        for e in (eo,es):
            assert sum(int(v["duration_ticks"]) for v in e)>0
        model=x["model"];B=x["batch"];M=B*model["heads"];D=model["head_dim"];KV=x["pim_kv_capacity"]
        geometry={"k":Layout(M,KV,D,hw.pim["channels"],4),
                  "v":ColumnSequentialLayout(M,D,KV,hw.pim["channels"],1)}
        nominal=CapturedIngress(hw,dict(plan["A_assumptions"]))
        cache={};count=Counter();nominal_ticks=0
        for e in eo:
            if e["category"]!="atu":continue
            key=(e["name"],int(e["token"]))
            if key not in cache:
                name,token=key;context=x["input_length"]+token
                if name in ("as.input","av.input"):
                    kind="k" if name=="as.input" else "v"
                    cost=nominal.input_cost(geometry[kind],D if kind=="k" else context)
                elif name in ("kv.k.index","kv.v.index"):
                    kind="k" if name=="kv.k.index" else "v"
                    values=np.zeros((M,D),np.float16)
                    words,_,_=(geometry[kind].k_update(context-1,values) if kind=="k"
                               else geometry[kind].v_update(context-1,values))
                    cost=nominal.update_cost(geometry[kind],words,values)
                else:raise ValueError("unknown ATU work, do not set zero: "+name)
                cache[key]=(dict(nominal.request),cost)
            request,cost=cache[key];count[key]+=1
            for field in ("read_bytes","write_bytes","vector_instructions"):
                assert int(e[field])==getattr(cost,field),"work reconstruction differs"
            assert int(e["duration_ticks"])==cost.upper_ticks,"nominal latency does not reconstruct"
            nominal_ticks+=cost.upper_ticks
        prep_soft=sum(int(e["duration_ticks"]) for e in es if e["category"]=="dla")
        assert x["timing"]["simulated_ticks"]-y["timing"]["simulated_ticks"]==nominal_ticks-prep_soft
        sampler=[e for e in es if e["name"]=="argmax"]
        assert len(sampler)==x["output_length"]
        old_sampler=sum(int(e["duration_ticks"]) for e in sampler)
        corrected_sampler=x["output_length"]*hw.elementwise("argmax",B*model["vocab"],B,model["vocab"],
            read_bytes=B*model["vocab"]*2,write_bytes=B*8).upper_ticks
        corrected_soft=y["timing"]["simulated_ticks"]-old_sampler+corrected_sampler
        def cost_with(W,L):
            ingress=AtuIngress(hw,dict(plan["A_assumptions"],routed_fp16_lanes_per_cycle=W,
                                     local_buffer_bytes_per_cycle=L))
            return sum(ingress.cost(**cache[k][0]).upper_ticks*n for k,n in count.items())
        for design in plan["designs"]:
            prep=cost_with(design["lanes_per_cycle"],design["buffer_bytes_per_cycle"])
            T=corrected_soft-prep_soft+prep
            rows.append(dict(point=point["id"],design=design["id"],batch=B,
                lanes_per_cycle=design["lanes_per_cycle"],buffer_bytes_per_cycle=design["buffer_bytes_per_cycle"],
                reconstructed_A_prep_ms=prep/hw.tick_hz*1000,software_prep_ms=prep_soft/hw.tick_hz*1000,
                device_total_estimate_ms=T/hw.tick_hz*1000,software_device_total_ms=corrected_soft/hw.tick_hz*1000,
                estimated_A_latency_change_percent=(T/corrected_soft-1)*100,
                label="Resource sensitivity on fixed placements; not a new hardware/LLM run"))
        for L in (64,256):
            upper=max(q[0]["clear_bytes"]//2+q[0]["scatter_lanes"] for q in cache.values())
            floor=cost_with(upper,L)
            minimum=None
            if floor<=prep_soft:
                low,high=1,upper
                while low<high:
                    middle=(low+high)//2
                    if cost_with(middle,L)<=prep_soft:high=middle
                    else:low=middle+1
                minimum=low
            limits.append(dict(point=point["id"],buffer_bytes_per_cycle=L,
                minimum_router_lanes_per_cycle=minimum,
                router_infinite_width_floor_prep_ms=floor/hw.tick_hz*1000,
                software_prep_ms=prep_soft/hw.tick_hz*1000,
                interpretation="None means local/lookup/source floor prevents a router-only solution"))
        for (name,token),(q,cost) in cache.items():
            requests.append(dict(point=point["id"],name=name,token=token,repetitions=count[(name,token)],**q))
        def footprint(grain):
            entries=model["layers"]*sum(math.ceil(l.physical_bytes/grain) for l in geometry.values())
            return entries*plan["A_assumptions"]["mapping_entry_bytes"]*2+plan["A_assumptions"]["streaming_buffer_bytes"]
        units=max(l.physical_bytes for l in geometry.values())//32
        lo,hi=1,units
        while lo<hi:
            mid=(lo+hi)//2
            if footprint(mid*32)<=plan["A_assumptions"]["sram_budget_bytes"]:hi=mid
            else:lo=mid+1
        checks.append(dict(point=point["id"],nominal_ticks_reproduced=nominal_ticks,
            software_prep_ticks=prep_soft,necessary_common_events_equal=True,
            old_argmax_ticks=old_sampler,corrected_argmax_ticks=corrected_sampler,
            SRAM_32B_grain_bytes=footprint(32),SRAM_16KiB_grain_bytes=footprint(16384),
            SRAM_budget_bytes=plan["A_assumptions"]["sram_budget_bytes"],minimum_grain_fitting_SRAM_bytes=lo*32,
            peak_full_payload_preparation_bytes=max(q["clear_bytes"]+q["scatter_lanes"]*2+q["metadata_bytes"] for q,_ in cache.values()),
            buffer_interpretation="Cumulative work is not peak SRAM occupancy; bounded streaming/handshake still needs explicit hardware integration"))
    for name,data in (("sensitivity.csv",rows),("break-even.csv",limits),("work-units.csv",requests)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    report=dict(status="passed_exact_nominal_work_reconstruction",rows=rows,break_even=limits,checks=checks,
        interpretation="No old latency or source is edited. Alternative ATU throughput/buffer settings are declared architectural hypotheses; no chosen best design is promoted to paper hardware.",
        precision_work_controls="Logical/physical work and fixed placement held constant; reduction/merge/GPU/PIM/transfer/sync retained in common total",
        sampler_erratum="Old trace already contains argmax; only its output traffic is corrected equally in both arms",
        formal_three_mechanism_completed=False,plan_sha256=sha(a.plan),source_sha256=sha(__file__))
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"break_even":limits,"rows":rows,"capacity":checks}))
    return 0
if __name__=="__main__":raise SystemExit(main())
