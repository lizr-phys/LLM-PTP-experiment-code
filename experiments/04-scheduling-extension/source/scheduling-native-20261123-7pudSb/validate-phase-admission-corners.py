"""Independently audit the GPT-2 stop guard at the four resource corners."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from runpy import run_path


HERE=Path(__file__).resolve().parent
STUDY=run_path(str(HERE/"audit-routing-phase-uncertainty.py"))
PIM,LINK=STUDY["RESOURCE_BOX"]


def ratio_at_corner(old,new,extra,p,u):
    baseline=sum(old.values())+p*old.get(PIM,0)+u*old.get(LINK,0)
    candidate=sum(new.values())+extra+p*new.get(PIM,0)+u*new.get(LINK,0)
    return Fraction(candidate,baseline)


def qualify(trace,p,u,reference):
    controls=trace["gate_extra_ticks"]
    upper=[]
    for a,b in zip(trace["baseline"],trace["candidate"],strict=True):
        possible=(ratio_at_corner(a,b,controls,k,l) for k,l in product((0,p),(0,u)))
        upper.append(max(possible))
        if controls>sum(a.values())/100:
            raise ValueError("Even incumbent lookup violates the modeled exit loss bound")
    def acceptable(m):
        return all(q<=Fraction(101,100) for q in upper[m:])
    positive=next((m for m in range(len(upper)) if acceptable(m)),None) if upper[-1]<1 else None
    target=next((m for m in range(len(upper)) if acceptable(m)),None) if upper[-1]<=Fraction(95,100) else None
    all_five=next((m for m in range(len(upper)) if all(q<=Fraction(95,100) for q in upper[m:])),None)
    expected=reference["stop_gate"]
    if (target!=expected["minimum_floor_to_admit"] or all_five!=expected["minimum_floor_for_all_five"]
            or reference["certifies_five_at_cap"]!=(target is not None)):
        raise ValueError("Full corner enumeration disagrees with the affine gate")
    return dict(pim_kernel_slower_pct=int(p*100),decode_link_slower_pct=int(u*100),
                cap_worst_reduction_pct=float((1-upper[-1])*100),
                minimum_floor_positive=positive,minimum_floor_meeting_five_at_cap=target,
                minimum_floor_for_five_at_every_exit=all_five,
                worst_admitted_regression_pct=(float((max(upper[positive:])-1)*100)
                                              if positive is not None else None))


def main(out):
    report=STUDY["load"]("phase-uncertainty-20261124/phase-uncertainty.json")
    rows=[]
    for trace in STUDY["gpt_curves"]():
        anchor,=[x for x in report["case_reports"]
                 if x["model"]==trace["model"] and x["case"]==trace["case"]]
        for s in anchor["scenarios"]:
            p=Fraction(s["pim_compute_upper_slower_pct"],100)
            u=Fraction(s["decode_link_upper_slower_pct"],100)
            rows.append(dict(input=trace["case"],**qualify(trace,p,u,s)))
    if len(rows)!=50:
        raise ValueError("Required two complete inputs and 25 source-aligned scenarios")
    result=dict(status="passed",evidence_scope="Four-corner exhaustive sensitivity replay, not injected hardware slowdown",
                inputs=2,per_input_cases=25,all_common_stop_points=65,
                rows=rows)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    for r in rows:
        if r["input"]==1 and r["pim_kernel_slower_pct"]==r["decode_link_slower_pct"]:
            print(r)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
