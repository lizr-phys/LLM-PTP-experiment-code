#!/usr/bin/env python3
"""Separate sparse active-KV coverage from a global PIM address-space table."""
import argparse,csv,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    s=Path(a.study);plan=read(s/"joint-01/plan.json");A=read(s/"A-resource-audit-01/report.json")
    par=plan["A_assumptions"];E=par["mapping_entry_bytes"];C=par["table_copies_reserved"];buf=par["streaming_buffer_bytes"];budget=par["sram_budget_bytes"];grain=par["management_granularity_bytes"]
    rows=[]
    for point in ("B1_GPU_attention","B4_GPU_attention"):
        check=next(x for x in A["checks"] if x["point"]==point)
        # At 32B every packed word is one entry; all geometries are word aligned.
        entries32=(check["SRAM_32B_grain_bytes"]-buf)//(E*C)
        active=entries32*32
        entries=math.ceil(active/grain)
        assert entries*E*C+buf==check["SRAM_16KiB_grain_bytes"]
        rows.append(dict(scope=point+"_active_KV_only",covered_bytes=active,grain_bytes=grain,entries=entries,table_bytes=entries*E*C,total_with_buffer_bytes=entries*E*C+buf,SRAM_fits=entries*E*C+buf<=budget,assumption="KV images only; no claim of all weights/activation/control/global address coverage"))
    hw=read(ROOT/plan["hardware"]);physical=int(hw["pim"]["memory_mib"])*2**20
    for scope,size in (("current_full_PIM_address_space",physical),("manuscript_16GiB_interpretation",16*2**30),("manuscript_16GB_decimal_interpretation",16_000_000_000)):
        entries=math.ceil(size/grain);tables=entries*E*C;total=tables+buf
        maxentries=(budget-buf)//(E*C)
        minG=math.ceil(math.ceil(size/maxentries)/32)*32
        assert math.ceil(size/minG)<=maxentries
        rows.append(dict(scope=scope,covered_bytes=size,grain_bytes=grain,entries=entries,table_bytes=tables,total_with_buffer_bytes=total,SRAM_fits=total<=budget,assumption="Dense one-entry-per-grain coverage; 16B entry, two copies and 64KiB buffer are prototype assumptions, not confirmed paper specs",minimum_32B_multiple_grain_for_budget=minG))
    out=Path(a.output);out.mkdir(exist_ok=False)
    report=dict(status="passed_mapping_coverage_accounting",rows=rows,
        assumptions=dict(entry_bytes=E,table_copies=C,buffer_bytes=buf,budget_bytes=budget,grain_bytes=grain),
        interpretation="The active-KV prototype fits the declared SRAM. A dense global map does not. Sparse/hierarchical/cached translation may reduce SRAM, but allocation, miss/lookup and synchronization costs would need an explicit implementation; none is silently assumed.",
        lower_bound_warning="Fixed entry storage and streaming buffer only; extra allocator/control/ECC/alignment costs are not included. Minimum grains are capacity bounds, not proposed final specifications.",
        manuscript_units="The draft says 16GB/16KB; GiB/KiB and decimal 16GB are shown separately. Prototype grain is explicitly 16384B.",
        formal_ATU_spec_selected=False,source_sha256=sha(__file__),
        artifact_sha256={str(p):sha(p) for p in (s/"joint-01/plan.json",s/"A-resource-audit-01/report.json",ROOT/plan["hardware"])})
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/"coverage.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(json.dumps({"status":report["status"],"rows":rows}))
    return 0
if __name__=="__main__":raise SystemExit(main())
