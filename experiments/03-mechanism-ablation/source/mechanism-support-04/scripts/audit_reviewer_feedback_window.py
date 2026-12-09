#!/usr/bin/env python3
"""Evaluate two causal feedback initializations on qualified operator timings."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from paise.hardware import Hardware
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_warmstart import WarmStartFeedback
from prepare_reviewer_ablation_profiles import HARDWARE, sha


def get_events(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def replay(events, feedback, window, hardware):
    states = {}
    results = []
    sample_cost = hardware.cost((window+2)*8, 24, window+12, 1, descriptor=False).upper_ticks
    for row in events:
        key = (row["layer"], row["operator"])
        if key not in states:
            states[key] = feedback(.8, window)
        state = states[key]
        pred = float(row["predicted_pim_ticks"])
        gpu = int(row["gpu_ticks"])
        pim = int(row["offline_matched_profile_pim_ticks"])
        eta_before = state.eta
        resource = "pim" if eta_before*pred < gpu else "gpu"
        actual = pim if resource == "pim" else gpu
        if resource == "pim":
            state.observe(actual, pred)
        results.append(dict(token=int(row["token"]), layer=int(row["layer"]),
                            operator=row["operator"], resource=resource,
                            eta_before=eta_before, eta_after=state.eta,
                            observations=state.observations, updates=state.updates,
                            actual_ticks=actual, control_ticks=sample_cost if resource=="pim" else 0))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    cases=args.study/"stress-01/cases"
    original_path=cases/"b8-atu-feedback/decisions.csv"
    original=get_events(original_path)
    static=get_events(cases/"b8-atu/decisions.csv")
    data=json.loads((cases/"b8-atu-feedback/result.json").read_text())
    hw=Hardware(HARDWARE)
    exact=replay(original,EMAFeedback,8,hw)
    for left,right in zip(original,exact,strict=True):
        for key in ("resource","eta_before","eta_after","observations","updates","actual_ticks"):
            if (float(left[key]) if key!="resource" else left[key])!=right[key]:
                raise ValueError(f"Replay drift in {key}")
    candidate=replay(original,WarmStartFeedback,8,hw)
    candidate_all=0
    original_all=0
    for before,after in zip(exact,candidate,strict=True):
        original_all += before["actual_ticks"] + before["control_ticks"]
        candidate_all += after["actual_ticks"] + after["control_ticks"]
    total = data["timing"]["simulated_ticks"]
    projected = total-original_all+candidate_all
    earliest={}
    for group,events in (("original",exact),("first_window",candidate)):
        earliest[group]={op:min((x["token"]+1 for x in events
                                if x["operator"]==op and x["resource"]=="gpu"),default=None)
                         for op in ("attention_scores","attention_values")}
    value=dict(status="passed_causal_replay", model="Frozen per-operator timing replay",
               core="Same completed observations, lambda .8 and window 8. The first complete "
                    "window initializes eta. Subsequent windows use the original EMA.",
               projected_original_ms=total/hw.tick_hz*1000,
               projected_first_window_ms=projected/hw.tick_hz*1000,
               projected_change_ms=(projected-total)/hw.tick_hz*1000,
               qualified_original_cases=len(exact),
               decisions_changed=sum(a["resource"]!=b["resource"] for a,b in zip(exact,candidate,strict=True)),
               original_feedback_count=sum(row["resource"]=="pim" for row in exact),
               new_feedback_count=sum(row["resource"]=="pim" for row in candidate),
               first_GPU_step=earliest,
               scope="Projection with unchanged functional shapes and per-call service. "
                     "New actual placements require a new full decode and numerical check.",
               compound_scope="Uses existing R2C2 warm-start variant. This is a research candidate.",
               references={str(p):sha(p) for p in (original_path,cases/"b8-atu/decisions.csv",
                                                   cases/"b8-atu-feedback/result.json",HARDWARE)})
    with args.output.open("x") as f:
        json.dump(value,f,indent=2);f.write("\n")
    print(json.dumps({k:v for k,v in value.items() if k!="references"}),flush=True)
    trace=args.output.with_suffix(".csv")
    with trace.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(candidate[0]))
        w.writeheader();w.writerows(candidate)


if __name__=="__main__":
    main()
