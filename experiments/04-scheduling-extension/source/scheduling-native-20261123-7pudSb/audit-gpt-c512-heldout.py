"""Estimate the exact original B16/C512 anchor using held-out PIM costs."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from runpy import run_path

read_evaluation = run_path(str(HERE / "evaluate-guarded-menu.py"))
HARDWARE, Hardware, load_planner, merge_folders, paired_case = (
    read_evaluation[name] for name in ("HARDWARE", "Hardware", "load_planner", "merge_folders", "paired_case")
)
from guarded_dispatch import LEGACY, dispatch, evaluate_menu, lookup_p95_ns

OLD = HERE.parent / "scheduling-scale-20261122-3B8ksf"
DEST = HERE / "gpt-c512-heldout"
SHAPE = ("gpt2_small",16,512)


def main():
    sources = (OLD/"native-gpt",DEST/"wide-train")
    priors = merge_folders(sources)[SHAPE]
    holdout = merge_folders((DEST/"wide-and-compact-heldout",))[SHAPE]
    if set(priors)!=set(holdout) or set(priors)!={512,1024}:
        raise ValueError("Both physical choices need their own calibration and holdout")
    for cap in priors:
        if (priors[cap]["input_sha256"]==holdout[cap]["input_sha256"] or
                priors[cap]["seed"]==holdout[cap]["seed"]):
            raise ValueError("The admission inputs overlap with the timing evidence")
    frozen = json.loads((DEST/"frozen-endpoints.json").read_text())
    if (frozen["status"]!="passed" or frozen["pim_checks"]!=4 or frozen["capacity"]!=512 or
            frozen["seed"] in {priors[512]["seed"],holdout[512]["seed"]} or
            [x["context"] for x in frozen["rows"]]!=[512,543]):
        raise ValueError("Frozen-prefix endpoint evidence is incomplete")
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    planner=load_planner()
    rows=[]
    startup_ns=1_172_501
    startup_ticks=round(startup_ns*hw.tick_hz/1e9)
    for steps in (2,8,16,32,64,128,256,400):
        row=paired_case(planner,hw,SHAPE,priors,holdout,steps)
        default,_,_,_=evaluate_menu(planner,hw,SHAPE,priors,steps)
        guard,old,new,_=evaluate_menu(planner,hw,SHAPE,priors,steps,
                                     setup_penalty_ticks=startup_ticks,
                                     lookup_budget_ticks=round(1000*hw.tick_hz/1e9))
        ref=row["manuscript_ticks"]
        lookup_ns=lookup_p95_ns({(SHAPE,steps):guard},SHAPE,steps,guard)
        if guard==LEGACY:
            elapsed=ref
        else:
            if guard!=default or dispatch({(SHAPE,steps):guard},SHAPE,steps)!=guard:
                raise ValueError("Cannot charge a different runtime route to this result")
            elapsed=row["unprotected_menu_ticks"]+(startup_ticks if guard.as_layers+guard.av_layers else 0)
        elapsed+=round(lookup_ns*hw.tick_hz/1e9)
        row.update(stressed_control_ns=startup_ns,with_budget_route=guard.choice,
                   with_budget_ema_predicted_ticks=old,with_budget_candidate_predicted_ticks=new,
                   with_budget_observed_ticks=elapsed,with_budget_reduction=1-elapsed/ref)
        rows.append(row)
    report=dict(status="passed",shape=dict(model=SHAPE[0],batch=16,context=512,layers=12),
                scope="One-layer native calibration/holdout, full ordered timing replay; no injected prior bias",
                frozen_endpoint_scope="One layer, independent seed and AS/AV correctness, separate from the full replay",
                training_seed=priors[512]["seed"],holdout_seed=holdout[512]["seed"],
                frozen_validation_seed=frozen["seed"],coverage=rows)
    with (DEST/"summary.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    usage=[(x["output_steps"],x["guarded_choice"],x["with_budget_route"],
           1-1/x["guarded_speedup_vs_ema"],x["with_budget_reduction"]) for x in rows]
    print(json.dumps(usage,indent=2),flush=True)


if __name__=="__main__":
    main()

