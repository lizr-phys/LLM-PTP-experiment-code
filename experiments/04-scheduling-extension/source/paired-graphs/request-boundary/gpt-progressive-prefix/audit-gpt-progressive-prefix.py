"""Test progressive prefix layout installation under unknown output length."""
from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
from runpy import run_path
from time import thread_time_ns


HERE = Path(__file__).resolve().parent
GATE = run_path(str(HERE / "output-horizon-gate.py"))
GPT = run_path(str(HERE / "run-gpt-long-request.py"))
load = GATE["load"]
HZ = GATE["HZ"]


def reserve(credit, elapsed, available, remaining, fixed, per_layer, guaranteed):
    """Spend already-earned savings plus one percent of the verified work."""
    if remaining * guaranteed < fixed + per_layer:
        return 0
    return max(0, min(available, (credit + elapsed // 100 - fixed) // per_layer))


def cost_control():
    rates = []
    count = 1024
    for shift in range(51):
        start = thread_time_ns()
        n = sum(reserve(i*1_000_000, 56_000_000_000, 12, 64, 0, 250_000_000, 15_000_000)
                for i in range(shift, shift+count))
        rates.append(ceil((thread_time_ns()-start)/count))
        if n <= 0:
            raise ValueError("Unexpected inactive staging benchmark")
    return sorted(rates)[48]


def cost_compiled_control(schedule):
    """Charge the full measured host loop for a previously compiled schedule."""
    if not schedule or not any(schedule):
        raise ValueError("A prepared schedule with real promotions is required")
    limits = len(schedule)
    rounds = []
    count = 1024
    for shift in range(51):
        used = 0
        begin = thread_time_ns()
        for position in range(shift, shift+count):
            used += schedule[position % limits]
        rounds.append(ceil((thread_time_ns()-begin)/count))
        if used <= 0:
            raise ValueError("Prepared lookup did not see a promotion")
    return sorted(rounds)[48]


def price_before_evaluation():
    base = GPT["BASE"]
    boundary = GPT["BOUNDARY"]
    planner = run_path(str(HERE.parent / "scheduling-scale-20261122-3B8ksf/choose-dual-prefix.py"))
    profile = HERE / "gpt-c512-r64"
    setup, device, witnesses = GPT["measure_probes"](profile)
    spec = base["SPECS"]["gpt2_small"]
    hw = base["Hardware"](base["HARDWARE"])
    batch, context, cap = (GPT[k] for k in ("BATCH", "CONTEXT", "STEPS"))
    canonical = load(profile/witnesses[0]["path"])["rows"][0]["canonical_kv_ticks"]
    source = planner["prefix"]
    prompt = boundary["common_prompt"](spec.name, batch, context, "recorded_graph")["total_ticks"]
    cumulative = [prompt]
    gain = []
    for z in range(context, context+cap):
        g = source.gpu_scores(hw,spec,batch,z).upper_ticks + source.gpu_values(hw,spec,batch,z).upper_ticks
        p = device + sum(planner["tail_cost"](hw,spec,batch,z,z-context+1,op) for op in ("AS","AV"))
        gain.append(g-p)
        cumulative.append(cumulative[-1]+planner["gpu_common"](hw,spec,batch,z,canonical)+spec.layers*g)
    if min(gain) <= 0:
        raise ValueError("Staging requires a profitable per-layer continuation")
    pressure = round(boundary["PRESSURE"]*hw.tick_hz/1e9)
    return spec.layers, tuple(cumulative), tuple(gain), setup, pressure, witnesses


def admission(old, gain, layers, setup, fixed, dispatch):
    """Compile each next step using a known cap and conservative prior costs."""
    enabled = 0
    credit = 0
    planned = []
    guaranteed = min(gain)
    for t, saving in enumerate(gain):
        credit -= dispatch
        startup = fixed if not enabled else 0
        count = reserve(credit,old[t],layers-enabled,len(gain)-t,startup,setup,guaranteed)
        if count:
            credit -= startup + setup*count
            enabled += count
        if 100*credit < -old[t]:
            raise ValueError("Installing a layout would exceed the one-percent ceiling")
        credit += enabled*saving
        planned.append(count)
    return planned


def evaluate(plan, old, gain, setup, fixed, dispatch):
    """Use the sealed numerical trace for the timing of every stopping point."""
    count = 0
    credit = 0
    worst = 0.
    promotions = []
    curves = []
    for t, (n,saving) in enumerate(zip(plan,gain,strict=True)):
        credit -= dispatch
        if n:
            fee = n*setup+(fixed if count == 0 else 0)
            credit -= fee
            count += n
            promotions.append(dict(step=t+1,added=n,active=count))
        during_layout = -credit / old[t]
        credit += count*saving
        after_decode = -credit / old[t+1]
        worst = max(worst,during_layout,after_decode)
        curves.append(dict(stop_after=t+1,slowdown=after_decode,active=count))
    return dict(final_reduction=credit/old[-1],worst_stop_regression=worst,
                active_at_cap=count,promotions=promotions,prefix_prices=curves)


def main(out, compiled_lookup):
    layers, old, gains, layout, control, witnesses = price_before_evaluation()
    trial = admission(old,gains,layers,layout+ceil(control/layers),0,0)
    dispatch_ns = cost_compiled_control(tuple(trial)) if compiled_lookup else cost_control()
    dispatch = round(dispatch_ns*HZ/1e9)
    curves = GATE["from_r64"]()
    if len(curves) != 2:
        raise ValueError("Require both independently completed numerical input pairs")
    scenarios = []
    for percentage in range(0,101,5):
        fixed = round(control*percentage/100)
        per_layer = layout+ceil((control-fixed)/layers)
        schedule = admission(old,gains,layers,per_layer,fixed,dispatch)
        observed = []
        for c in curves:
            seen_old = tuple(c.prompt + tick for tick in c.old)
            increments = tuple((c.old[t+1]-c.old[t])-(c.new[t+1]-c.new[t])
                               for t in range(c.maximum))
            if (seen_old != old or any(x % layers for x in increments)
                    or tuple(x//layers for x in increments) != gains
                    or c.new[0] != layers*layout+control):
                raise ValueError("Staged price predictions do not match the independent numerical traces")
            observed.append(evaluate(schedule, seen_old, tuple(x//layers for x in increments),
                                     per_layer,fixed,dispatch))
        if any(r["worst_stop_regression"] > .01 for r in observed):
            raise ValueError("A measured stopping position exceeded the tolerated regret")
        scenarios.append(dict(fixed_cpu_share_pct=percentage,charged_upfront_ticks=fixed,
                              charged_per_layer_ticks=per_layer,per_input=observed))
    winner = [row["fixed_cpu_share_pct"] for row in scenarios
              if all(r["final_reduction"] >= .05 for r in row["per_input"])]
    result = dict(status="passed", scope="Progressive layout timing replay on two completed GPT-2 R64 traces",
                  evidence_boundary="No live progressive execution. Fraction of host preparation deferrable by layer is a sensitivity input.",
                  prefill_and_decode=True, layer_install_ticks=layout, layers=layers,
                  cap=len(gains), fixed_gate_regret_ceiling=.01, control_pressure_ticks=control,
                  host_decision_p95_ns=dispatch_ns, precompiled_decisions=compiled_lookup,
                  native_probe_sources=witnesses,
                  maximum_tested_upfront_share_passing_five_percent=max(winner,default=None),
                  scenarios=scenarios)
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print("GPT-2 B16/C512/R64", "max passing fixed CPU share", max(winner,default=None))
    for row in scenarios:
        if row["fixed_cpu_share_pct"] in set(winner[-1:] + [0,25,50,75,100]):
            print(row["fixed_cpu_share_pct"],
                  {k: v for k, v in row["per_input"][0].items() if k != "prefix_prices"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--compiled-lookup",action="store_true")
    args = parser.parse_args()
    main(args.out,args.compiled_lookup)
