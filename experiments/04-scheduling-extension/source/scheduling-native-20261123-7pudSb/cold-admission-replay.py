"""Compare charging a cold table after selection with charging it at admission."""
import csv
import json
from pathlib import Path

here=Path(__file__).resolve().parent
root=here/"guarded-menu-routine"
with (root/"all-cases.csv").open(newline="") as stream:
    rows=list(csv.DictReader(stream))
rate=json.loads((root/"summary.json").read_text())["architectural_tick_hz"]
upper=json.loads((here/"gpt-native/initialization.json").read_text())["host_admission_ns"]
costs=(0,50_000,500_000,upper)
points=[]
for prep_ns in costs:
    penalty=round(prep_ns*rate/1e9)
    for r in rows:
        baseline=int(r["manuscript_ticks"])
        proposed=int(r["unprotected_menu_ticks"])
        predictor_old=int(r["predicted_ema_ticks"])
        predictor_new=int(r["predicted_unprotected_ticks"])
        installed=r["guarded_choice"]=="compiled" and int(r["as_layers"])+int(r["av_layers"])>0
        fee=penalty if installed else 0
        control=round(int(r["control_ns_p95_lookup"])*rate/1e9)
        accepted=r["guarded_choice"]=="compiled"
        keep=accepted and predictor_new+fee+control<predictor_old
        early_cost=(proposed+fee if keep else baseline)+control
        after_cost=int(r["guarded_ticks"])+fee
        points.append(dict(model=r["model"],batch=int(r["batch"]),context=int(r["context"]),
            steps=int(r["output_steps"]), assumed_extra_pim_install_ns=prep_ns,
            hot_choice=r["guarded_choice"],cold_choice="compiled" if keep else "manuscript-ema",
            baseline_ticks=baseline,charged_after_selection_ticks=after_cost,charged_before_choice_ticks=early_cost,
            before_choice_ratio=early_cost/baseline,after_selection_ratio=after_cost/baseline))
with (here/"cold-admission-matrix.csv").open("x",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(points[0]))
    writer.writeheader()
    writer.writerows(points)
summary=[]
for prep_ns in costs:
    for group in ("routine","long_or_batch"):
        target=[r for r in points if r["assumed_extra_pim_install_ns"]==prep_ns and
                ((r["batch"]<=4 and r["context"]<=512)==(group=="routine"))]
        for method,key in (("charge_after_selection","after_selection_ratio"),("charge_before_choice","before_choice_ratio")):
            ratios=[r[key] for r in target]
            summary.append(dict(assumption_ns=prep_ns,group=group,policy=method,cases=len(ratios),
                                worst_regression=max(ratios)-1,
                                count_regress_above_1pct=sum(x>1.01 for x in ratios),
                                count_gain_at_least_5pct=sum(x<=.95 for x in ratios)))
result=dict(status="passed",kind="sensitivity replay using measured GPT cold-table cost as a cross-shape stress input",
            startup_ns_from_gpt=upper,policy_uses_holdout_for_admission=False,summary=summary)
with (here/"cold-admission-audit.json").open("x") as fp:
    json.dump(result,fp,indent=2)
    fp.write("\n")
print(json.dumps([r for r in summary if r["assumption_ns"]==upper],indent=2))

