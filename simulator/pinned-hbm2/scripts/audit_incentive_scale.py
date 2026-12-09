#!/usr/bin/env python3
"""Check the actual PAISE incentive's time horizon before proposing normalization."""
import argparse,hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    plan=read(a.plan);rows=[];sources={}
    layers=12  # The frozen source is explicitly GPT2-small; verify source geometry below.
    for item in plan["points"]:
        d=Path(item["static"]);pd=read(d/"paper-decisions.json");H=pd["actual_horizon"]
        for coeff in pd["plans"][str(H)]["allocation"]["coefficients"]:
            G=coeff["gpu_ticks"];P=coeff["pim_ticks"]+coeff["runtime_dla_ticks"];I=coeff["init_ticks"]
            normalized=coeff["incentive_ticks"]/(H*layers)
            expected=G-P-I/H
            assert math.isclose(normalized,expected,rel_tol=1e-12,abs_tol=1e-5)
            # In the shared-resident experiment initialization is already paid.
            resident=normalized+I/H
            assert math.isclose(resident,G-P,rel_tol=1e-12,abs_tol=1e-5)
            rows.append(dict(point=item["id"],operator=coeff["operator"],horizon=H,layers=layers,
                aggregate_incentive_ticks=coeff["incentive_ticks"],per_call_incentive_ticks=normalized,
                GPU_ticks=G,predicted_full_PIM_ticks=P,initialization_ticks=I,
                aggregate_to_per_call_factor=H*layers,resident_per_call_incentive_ticks=resident,
                identity_verified=True))
        sources[str(d/"paper-decisions.json")]=sha(d/"paper-decisions.json")
    report=dict(status="passed_incentive_scale_identity",rows=rows,
        source_model="Frozen GPT2-small native-fragment studies, 12 decoder layers in their planner",
        proposal="U_call = U_PAISE/(H*L). For already-resident shared KV, add back I/H. Then U_call_resident = G-P0, and subtracting P0*(eta-1) equals G-eta*P0.",
        limitation="A proposal for an explicit consistent definition, not automatic adoption of a manuscript formula. Actual initialization remains charged; sunk-cost adjustment changes incremental placement, not measured work.",
        paper_B_formula_selected=False,formal_three_mechanism_completed=False,
        artifact_sha256=sources,source_sha256=sha(__file__))
    out=Path(a.output);out.mkdir(exist_ok=False);(out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"rows":rows}))
    return 0
if __name__=="__main__":raise SystemExit(main())
