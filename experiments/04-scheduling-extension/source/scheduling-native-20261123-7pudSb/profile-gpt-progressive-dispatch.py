"""Measure a single precompiled lookup for both promotion and placement."""
import json
from math import ceil
from pathlib import Path
from runpy import run_path
from time import thread_time_ns

HERE = Path(__file__).resolve().parent
MODELS = run_path(str(HERE/"run-gpt-progressive-graph.py"))
PLANNER = run_path(str(HERE/"audit-gpt-progressive-prefix.py"))


class PlanTarget:
    pass


def actions_for(installs, maps):
    return tuple((installs.get(s,0), route) for s,route in enumerate(maps,start=1))


def p95_compiled_actions(actions, expected):
    samples = []
    target = PlanTarget()
    slots, block = len(actions), 1024
    for shift in range(51):
        changed = 0
        begin = thread_time_ns()
        for i in range(shift,shift+block):
            add, target.plan = actions[i%slots]
            changed += add
        samples.append(ceil((thread_time_ns()-begin)/block))
        if changed != expected*(block//slots):
            raise ValueError("A precompiled plan skipped a placement")
    return sorted(samples)[48]


def p95_independent_lookup(installs, maps, expected):
    samples = []
    target = PlanTarget()
    slots, block = len(maps), 1024
    for shift in range(51):
        changed = 0
        begin = thread_time_ns()
        for i in range(shift,shift+block):
            pos = i%slots
            changed += installs.get(pos+1,0)
            target.plan = maps[pos]
        samples.append(ceil((thread_time_ns()-begin)/block))
        if changed != expected*(block//slots):
            raise ValueError("A separate lookup skipped a placement")
    return sorted(samples)[48]


def main():
    read = MODELS["read"]
    run = MODELS["ROOT"]
    spec = MODELS["BASE"]["SPECS"]["gpt2_small"]
    late = read(run/"late-layout-native.json")
    installs, maps, _, install_price, schedule = MODELS["selected_schedule"](1,late,spec)
    actions = actions_for(installs,maps)
    prepared, divided = [], []
    for _ in range(7):
        prepared.append(p95_compiled_actions(actions,spec.layers))
        divided.append(p95_independent_lookup(installs,maps,spec.layers))
    layers, old, gain, _, _, _ = PLANNER["price_before_evaluation"]()
    if layers != spec.layers:
        raise ValueError("Wrong model layer count")
    charges = dict(published=schedule["host_decision_p95_ns"],action_lookup=max(prepared),
                   two_lookups_local=max(divided),
                   two_lookups_top_level=read(run/"live-shape-control-microbench.json")["worst_p95_block_average_ns"])
    use = [a for a,_ in actions]
    repriced = {}
    for name,value in charges.items():
        r = PLANNER["evaluate"](use,old,gain,install_price,0,round(value*PLANNER["HZ"]/1e9))
        repriced[name] = {k: v for k,v in r.items() if k not in ("prefix_prices","promotions")}
    answer = dict(status="passed",
                  scope="Measured host lookup repricing of the same compiled actions",
                  one_lookup_p95_ns=prepared,two_lookups_local_p95_ns=divided,
                  conservative_charges_ns=charges,known_plan_repriced=repriced,
                  promotions_commute_with_lookup_representation=True)
    with (run/"optimized-control-microbench.json").open("x") as out:
        json.dump(answer,out,indent=2)
        out.write("\n")
    print(json.dumps(answer,indent=2))


if __name__ == "__main__":
    main()
