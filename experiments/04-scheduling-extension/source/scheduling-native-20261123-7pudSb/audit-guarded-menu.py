"""Check Fig. 7 denominator and expose sensitivity to one-time table installation."""
import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
import json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("matrix",type=Path)
p.add_argument("--output",type=Path,required=True)
args=p.parse_args()
parent=Path(__file__).parent
audit=json.loads((args.matrix/"summary.json").read_text())
if audit["status"]!="passed":
    raise ValueError("Expected a complete matched matrix")
with (args.matrix/"all-cases.csv").open(newline="") as source:
    rows=list(csv.DictReader(source))
rate=audit["architectural_tick_hz"]
load_anchor=json.loads((parent/"gpt-native/initialization.json").read_text())["host_admission_ns"]
points=(0,50_000,500_000,load_anchor)
layer_counts={"gpt2_small":12,"llama2_7b":32}
denom={
    "manuscript_ticks":"ema_over_paise","eight_stop_ticks":"eight_stop_over_paise",
    "same_info_ema_ticks":"same_info_over_paise","guarded_ticks":"guarded_over_paise",
    "legal_oracle_ticks":"oracle_over_paise",
}
groups=defaultdict(list)
r32=[]
for r in rows:
    b,c,n,l,t=(int(r[key]) for key in ("batch","context","output_steps","layers","completed_tasks"))
    if (l,t)!=(layer_counts[r["model"]],b*n) or r["train_seed"]==r["holdout_seed"]:
        raise ValueError("Mismatch in model, completed output count or seed")
    for column,value in denom.items():
        if not isclose(int(r[column])/int(r["paise_ticks"]),float(r[value]),rel_tol=1e-12):
            raise ValueError("A Fig. 7 point has a mismatched denominator")
    baseline=int(r["manuscript_ticks"])
    guarded=int(r["guarded_ticks"])
    if int(r["legal_oracle_ticks"])>guarded:
        raise ValueError("A candidate exceeds its own legal bound")
    applies=r["guarded_choice"]=="compiled" and int(r["as_layers"])+int(r["av_layers"])>0
    segment="routine" if b<=4 and c<=512 else "long_or_batch"
    groups[segment].append((baseline,guarded,applies))
    if n==32:
        outcome={key:r[key] for key in ("model","batch","context","output_steps","guarded_choice",
                                        "guarded_speedup_vs_same_info","legal_speedup_bound_vs_ema")}
        outcome["latency_cut"] = 1-guarded/baseline
        outcome["budget_for_additional_cost_at_5pct_ms"]=(.95*baseline-guarded)*1e3/rate
        outcome["cold_table_sensitivity_latency_cut"]=1-(guarded+applies*load_anchor*rate/1e9)/baseline
        r32.append(outcome)
summary=[]
for group,values in sorted(groups.items()):
    for extra in points:
        ratios=[(new+applies*extra*rate/1e9)/old for old,new,applies in values]
        summary.append(dict(group=group,cases=len(ratios),added_cold_table_ns=extra,
                            worst_regression=max(ratios)-1,
                            count_above_5pct=sum(v<=.95 for v in ratios),
                            count_regress_above_1pct=sum(v>1.01 for v in ratios)))
out=dict(status="passed",source_matrix=args.matrix.name,cases=len(rows),
         scope="Extra dispatch startup sensitivity charged only for accepted PIM routes.",
         measured_gpt_one_time_table_ns=load_anchor,
         r32=r32,sensitivity=summary)
with args.output.open("x") as f:
    json.dump(out,f,indent=2)
    f.write("\n")
print(json.dumps(out,indent=2))

