"""Fit guarded routes on one seed and replay all policies on independent profiles."""
import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(SOURCE))
from admission import HARDWARE, SPECS, Hardware, read_profiles
from guarded_dispatch import LEGACY, evaluate_menu, lookup_p95_ns
from guarded_cost import build_workload, legal_optimum, manuscript_ticks, matching_info_plan, original_plan

LENGTHS=(2,8,10,20,32,40,60,80,100,150,200,250,300,350,400)


def load_planner():
    src=importlib.util.spec_from_file_location("guarded_joint_scheduler",SOURCE/"choose-dual-prefix.py")
    if src is None or src.loader is None:
        raise RuntimeError("Cannot load the verified joint-layout planner")
    module=importlib.util.module_from_spec(src)
    sys.modules[src.name]=module
    src.loader.exec_module(module)
    return module


def merge_folders(folders):
    shapes={}
    for folder in folders:
        for shape,tiers in read_profiles(folder).items():
            stored=shapes.setdefault(shape,{})
            for cap,value in tiers.items():
                if cap in stored and stored[cap]!=value:
                    raise ValueError(f"Conflicting inputs for {shape} capacity {cap}")
                stored[cap]=value
    return shapes


def gather(model):
    if model=="gpt":
        train=merge_folders([SOURCE/"native-gpt",SOURCE/"native-gpt-mid-tier",HERE/"routine-gpt-train"])
        valid=merge_folders([SOURCE/"native-gpt-holdout",SOURCE/"native-gpt-mid-tier-holdout",HERE/"routine-gpt-test"])
    else:
        train=merge_folders([SOURCE/"native-llama",HERE/"routine-llama-train"])
        valid=merge_folders([SOURCE/"native-llama-holdout",HERE/"routine-llama-test"])
    for shape in sorted(train.keys() & valid.keys()):
        common=train[shape].keys() & valid[shape].keys()
        if not common:
            continue
        prior={cap:train[shape][cap] for cap in sorted(common)}
        tape={cap:valid[shape][cap] for cap in sorted(common)}
        for cap in common:
            if (prior[cap]["seed"]==tape[cap]["seed"] or
                    prior[cap]["input_sha256"]==tape[cap]["input_sha256"]):
                raise ValueError(f"Repeated training and test input for {shape} capacity {cap}")
        yield shape,prior,tape


def paired_case(planner,hw,shape,prior,tape,steps):
    work=build_workload(planner,hw,shape,steps,tape)
    original,score=original_plan(hw,work,prior)
    peer,peer_score=matching_info_plan(planner,hw,work,prior)
    paise=manuscript_ticks(hw,work,tape,original,score,"paise")
    ema=manuscript_ticks(hw,work,tape,original,score,"manuscript-ema")
    early=manuscript_ticks(hw,work,tape,original,score,"eight-stop")
    equal=manuscript_ticks(hw,work,tape,peer,peer_score,"same-info-ema")
    selected,old_est,new_est,menu=evaluate_menu(planner,hw,shape,prior,steps)
    table={(shape,steps):selected}
    ns=lookup_p95_ns(table,shape,steps,selected)
    selection_charge=round(ns*hw.tick_hz/1e9)
    new=planner.estimate(hw,work.spec,work.batch,work.context,steps,menu,tape,True)
    selected_cost=(ema if selected==LEGACY else new)+selection_charge
    oracle,occupied=legal_optimum(planner,hw,work,tape)
    for trial in (paise,ema,early,equal,new,selected_cost):
        if trial<oracle:
            raise ValueError(f"Ledger beats legal oracle. {shape} R{steps}: {trial}, {oracle}")
    return dict(model=shape[0],batch=shape[1],context=shape[2],layers=work.spec.layers,
                output_steps=steps,completed_tasks=shape[1]*steps,
                train_seed=next(iter(prior.values()))["seed"],holdout_seed=next(iter(tape.values()))["seed"],
                guarded_choice=selected.choice,as_mode=selected.as_mode,av_mode=selected.av_mode,
                as_capacity=selected.as_capacity,av_capacity=selected.av_capacity,
                as_layers=selected.as_layers,av_layers=selected.av_layers,
                control_ns_p95_lookup=ns,paise_ticks=paise,manuscript_ticks=ema,eight_stop_ticks=early,
                same_info_ema_ticks=equal,unprotected_menu_ticks=int(new),guarded_ticks=int(selected_cost),
                legal_oracle_ticks=oracle,legal_oracle_rows=occupied,
                ema_over_paise=ema/paise,eight_stop_over_paise=early/paise,
                same_info_over_paise=equal/paise,guarded_over_paise=selected_cost/paise,
                oracle_over_paise=oracle/paise,guarded_speedup_vs_ema=ema/selected_cost,
                guarded_speedup_vs_same_info=equal/selected_cost,legal_speedup_bound_vs_ema=ema/oracle,
                predicted_ema_ticks=old_est,predicted_unprotected_ticks=int(new_est))


def main(out):
    out.mkdir(exist_ok=False)
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    planner=load_planner()
    rows=[]
    for model in ("gpt","llama"):
        for shape,prior,tape in gather(model):
            for steps in LENGTHS:
                if shape[2]+steps-1<=SPECS[shape[0]].max_sequence:
                    rows.append(paired_case(planner,hw,shape,prior,tape,steps))
            print("REPLAY",shape,sorted(prior),flush=True)
    if len({x["model"] for x in rows})!=2:
        raise ValueError("Expected both model families")
    with (out/"all-cases.csv").open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results={}
    scenarios={"all":rows,
               "routine":[r for r in rows if r["batch"]<=4 and r["context"]<=512],
               "long_or_batch":[r for r in rows if r["batch"]>=8 or r["context"]>=1024]}
    for group,selected in scenarios.items():
        if not selected:
            continue
        ratios=[r["guarded_speedup_vs_ema"] for r in selected]
        results[group]=dict(cases=len(selected),models=sorted({x["model"] for x in selected}),
                            min_speedup=min(ratios),median_speedup=statistics.median(ratios),max_speedup=max(ratios),
                            count_above_5pct=sum(1-1/u>=.05 for u in ratios),
                            count_regress_above_1pct=sum(1/u-1>.01 for u in ratios))
    negative=[r for r in rows if r["guarded_ticks"]>r["manuscript_ticks"]]
    with (out/"regressions.csv").open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(negative)
    hashes={}
    for path in sorted({Path(__file__), HERE/"guarded_cost.py",HERE/"guarded_dispatch.py",HARDWARE,
                        SOURCE/"admission.py",SOURCE/"prefix-model.py",SOURCE/"choose-dual-prefix.py"}):
        hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
    report=dict(status="passed",sections=results,architectural_tick_hz=hw.tick_hz,
                scope="Independent representative native PIM receipts, full modeled serial decoder graph."
                      " Initial hardware PIM samples reused across output positions; GPU and suffix work grow."
                      " Main metric = policy total ticks / same-shape PAISE reconstruction.",
                oracle_scope="Known test receipt, fixed physical layout choices, optional full-operation PIM/GPU"
                             " decisions per step plus immutable prefix options, no free missing mirror updates.",
                controller_clock_scope="p95 of 51 paired 1024-dispatch blocks, charging the full block time divided by dispatch count",
                regressed_cases=len(negative),source_sha256=hashes)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out",type=Path,required=True)
    main(args.parse_args().out)

