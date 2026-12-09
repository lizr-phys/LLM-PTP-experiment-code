"""Add Llama2 R200 early exits and replay the actual EMA feedback under bounded phase drift."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from hashlib import file_digest
from io import StringIO
import json
from pathlib import Path
from runpy import run_path

from paise.feedback_rule_study import feedback_score
from paise.r2c2_feedback import EMAFeedback


HERE = Path(__file__).resolve().parent
BASE = run_path(str(HERE/"audit-llama-r200-sampled-grid.py"))
STRESS = run_path(str(HERE/"audit-routing-phase-uncertainty.py"))
OLD,NEW = BASE["arms"]


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def assemble():
    meta=BASE["load"](HERE/"llama-r200-sampled-grid/result.json")
    L=BASE["LONG"]
    spec, hw, plans, timing, identity=L["context_prior"]()
    if meta["status"]!="passed" or any(meta["source_sha256"].get(k)!=v for k,v in identity.items()):
        raise ValueError("Per-position prices must reuse the sealed sample sources")
    native=BASE["NATIVE"]
    rows,_=L["receipts"](L["ENDPOINTS"],native["CONTEXTS"],native["SEEDS"])
    with redirect_stdout(StringIO()):
        traces={arm:BASE["price_route"](spec,hw,arm,plans,timing[arm]) for arm in (OLD,NEW)}
    BASE["bind_endpoints"](rows,traces)
    edges=BASE["price_edges"](spec,hw)
    fixed=BASE["BOUNDARY"]["common_prompt"](spec.name,BASE["batch"],BASE["initial"],"recorded_graph")
    if fixed["total_ticks"]!=meta["shared_prefill_ticks"]:
        raise ValueError("The common request accounting changed")
    curves={}
    for arm,(setup,items,feedback) in traces.items():
        contract=meta["policies"][arm]
        initial=Counter(fixed["costs_ticks"])
        initial.update(cold_layout=spec.layers*sum(setup.values()),
                       extra_control=contract["extra_control_ticks"])
        if initial["cold_layout"]!=sum(contract["layout_phases_ticks"].values()):
            raise ValueError("Cold layout price drifted")
        acc=[initial]
        tally=Counter()
        for slot in items:
            per_step=Counter({phase:cost*spec.layers for phase,cost in slot["phases"].items()})
            per_step.update(edges)
            tally.update(per_step)
            acc.append(acc[-1]+STRESS["components"](per_step))
        nonzero = {k:v for k,v in contract["decode_phases_ticks"].items() if v}
        if ({k:v for k,v in tally.items() if v}!=nonzero
                or sum(acc[-1].values())!=contract["whole_request_ticks"]):
            raise ValueError("Per-position phases did not match the full R200 receipt")
        curves[arm]=acc
    _,old_records,feedback=traces[OLD]
    forecasts = plans[2]
    prof=forecasts[BASE["names"]["AS"]]
    return curves, meta, prof, old_records, feedback


def replay_baseline(profile,records,feedback,pim_delay,link_delay):
    engine=EMAFeedback(.8,8)
    seen=0
    minimum=float("inf")
    moved=("as.align","as.pim_read","as.link_return","kv.k.wait","kv.k.rmw_read","kv.k.write")
    def score(row,state):
        return feedback_score("algorithm1_subtract",row["static_incentive_ticks"],
                              row["predicted_pim_ticks"],profile["gpu_ticks"],state.eta)
    def estimated(row,ops):
        return row["observed_pim_ticks"]+pim_delay*ops.get("as.kernel",0)+link_delay*sum(ops.get(k,0) for k in moved)
    frozen_eta = None
    frozen_min=float("inf")
    window=[]
    for i,(record,row) in enumerate(zip(records,feedback,strict=True)):
        expected=row["predicted_pim_ticks"]
        if (i!=row["token"] or row["resource"]!="pim"
                or expected!=profile["pim_ticks"]+profile["runtime_ticks"]):
            raise ValueError("The original PIM feedback receipt is not step-aligned")
        if not pim_delay and not link_delay:
            if engine.eta!=row["eta_before"] or score(row,engine)!=row["corrected_incentive_ticks"]:
                raise ValueError("The nominal EMA recurrence did not match exactly")
        result=score(row,engine)
        minimum=min(minimum,result)
        frozen_value=(row["static_incentive_ticks"] if frozen_eta is None else
                      feedback_score("algorithm1_subtract",row["static_incentive_ticks"],expected,
                                     profile["gpu_ticks"],frozen_eta))
        frozen_min=min(frozen_min,frozen_value)
        if min(result,frozen_value)<=0:
            raise ValueError("The proposed time stress changes a baseline routing decision")
        observation=estimated(row,record["operations"])
        engine.observe(observation,expected)
        if frozen_eta is None:
            window.append(observation/expected)
            if len(window)==8:
                frozen_eta=sum(window)/8
        if not pim_delay and not link_delay and engine.eta!=row["eta_after"]:
            raise ValueError("A nominal PIM time was incorrectly charged")
        seen+=1
    return dict(steps_per_layer_with_pim_as=seen,gpu_av_stays_nonresident=True,
                minimum_original_ema_score=minimum,minimum_eight_observation_freeze_score=frozen_min)


def main(out):
    curves,meta,profile,old_records,feedback=assemble()
    trace=dict(model="Llama2-7B",shape="B8/C1024/R200",case="same_native_envelope",
               baseline=curves[OLD],candidate=curves[NEW],
               gate_extra_ticks=meta["gate_lookup_ticks"],steps=BASE["steps"],
               evidence="shape replay of the exact native envelope and numerically verified full-request total")
    stress=STRESS["measure"](trace)
    checks=[]
    scenarios=STRESS["PERCENTAGES"]
    for p,t in ((0,0),(max(scenarios),max(scenarios))):
        verdict=replay_baseline(profile,old_records,feedback,p/100,t/100)
        checks.append(dict(pim_compute_slower_pct=p,decode_link_slower_pct=t,**verdict))
    result=dict(status="passed",scope=trace["evidence"],
                explanation="EMA correction receives the perturbed completed AS times. The training predictions and static placement are kept as recorded.",
                ema_and_early_stop_route_checks=checks,resource_multipliers_are_assumptions=True,
                comparison_monotone="Both multipliers only increase observed times and the EMA correction is convex in timing ratios.",
                source_sha256=digest(Path(__file__)),whole_request_phase_sensitivity=stress)
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(checks,indent=2),flush=True)
    for r in stress["scenarios"]:
        if r["pim_compute_upper_slower_pct"]==r["decode_link_upper_slower_pct"]:
            print(r,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
