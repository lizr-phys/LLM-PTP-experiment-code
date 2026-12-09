"""Check how calibrated serial route margins change with component-specific slowdowns."""
from argparse import ArgumentParser
from collections import Counter
import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
HZ = 1_200_000_000_000
MS = HZ // 1000
PIM = "pim_compute"
LINK = "decode_transfer_and_sync"
RESOURCE_BOX = (PIM, LINK)
FIVE = Fraction(95,100)
LOSS_LIMIT = Fraction(101,100)
PERCENTAGES = (0,10,25,50,100)


def load(relative):
    return json.loads((HERE/relative).read_text())


def components(costs):
    row = Counter(costs)
    row[LINK] += row.pop("transfer",0)+row.pop("sync",0)
    if any(v<0 for v in row.values()):
        raise ValueError("Measured component charges must all be nonnegative")
    return row


def gpt_curves():
    root = Path("gpt-c512-r64")
    proof = run_path(str(HERE/"audit-complete-gpt-r64-pairs.py"))
    budget = load(root/"endpoint-priced-request.json")
    floor_audit = load("horizon-gate/complete-gpt-pairs.json")
    lookup = round(floor_audit["lookup_cpu_ns_p95_per_dispatch"]*HZ/1e9)
    witness = max((slot["split_parts"] for r in budget["native_witnesses"]
                   for slot in load(root/r["path"])["rows"]),
                  key=lambda d:sum(t for k,t in d.items() if k not in ("gpu_compute","kv_update")))
    native = {k:v for k,v in witness.items() if k not in ("gpu_compute","kv_update")}
    curves=[]
    for ix in range(2):
        row, _ = proof["verify"](ix,budget)
        layers = row["layers"]
        old = [Counter(row["prompt_ticks"])]
        new = [old[0]+Counter(cold_layout=row["candidate_native_setup_ticks"],
                              extra_control=row["candidate_control_tick_sensitivity"])]
        folder = HERE/root/f"input-{ix+1}"
        phase_rows = [[json.loads(line)["phases_ticks"] for line in (folder/f"{name}-graph.jsonl").read_text().splitlines()]
                      for name in ("ema","candidate")]
        per_token_native = {k:v*layers for k,v in native.items()}
        for a,b in zip(*phase_rows,strict=True):
            old.append(old[-1]+Counter(a))
            new.append(new[-1]+Counter(b)+Counter(per_token_native))
        if (sum(old[-1].values())!=row["original_request_ticks"]
                or sum(new[-1].values())!=row["candidate_request_ticks"]
                or len(old)!=row["steps"]+1):
            raise ValueError("GPT-2 stressed ledger does not close against the accepted graph")
        curves.append(dict(model="GPT-2-small",shape="B16/C512/R64",case=ix+1,
                           baseline=[components(k) for k in old],candidate=[components(k) for k in new],
                           gate_extra_ticks=lookup,steps=row["steps"],evidence="two complete pretrained numerical pairs with sampled native price"))
    return curves


def llama_cases():
    roots = HERE/"llama-c1024-r200-graphs"
    extra = load("llama-r200-sampled-grid/result.json")["gate_lookup_ticks"]
    rows=[]
    for seed in (93611,93629):
        code=roots/f"seed-{seed}.exit"
        if not code.is_file():
            continue
        if code.read_text().strip()!="0":
            raise ValueError(f"Numerical experiment {seed} has a terminal failure")
        comparison=load(roots/f"seed-{seed}"/"comparison.json")
        costs=[]
        common=Counter(comparison["prefill_phases"])
        for arm in ("manuscript-ema","hybrid"):
            slot=comparison["counters"][arm]
            row=common+components(slot["decode_phases"])
            row.update(cold_layout=sum(slot["layout_phases"].values()),extra_control=slot["host_pressure_ticks"])
            if sum(row.values())!=slot["request_ticks"]:
                raise ValueError("Llama2 stressed ledger does not close against the accepted graph")
            costs.append(row)
        if comparison["layers"]!=32 or comparison["output_positions_per_arm"]!=1600:
            raise ValueError("Expected the full Llama2 R200 graph")
        rows.append(dict(model="Llama2-7B",shape="B8/C1024/R200",case=seed,
                         baseline=[costs[0]],candidate=[costs[1]],
                         gate_extra_ticks=extra,steps=comparison["steps"],
                         evidence="full numeric R200 pair plus sampled native price envelope"))
    return rows


def margin(old,new,ratio,up):
    """Worst margin under nonnegative shared time perturbations in the supplied box."""
    base=ratio*sum(old.values())-sum(new.values())
    for k, span in up.items():
        slope=ratio*old.get(k,0)-new.get(k,0)
        base+=min(slope,0)*span
    return base


def check_box(old,new,up):
    for ratio in (FIVE, LOSS_LIMIT):
        corners=[]
        for active in product((0,1),repeat=len(up)):
            point={k:v*x for (k,v),x in zip(up.items(),active,strict=True)}
            base=sum(t*(1+point.get(k,0)) for k,t in old.items())
            trial=sum(t*(1+point.get(k,0)) for k,t in new.items())
            corners.append(ratio*base-trial)
        if min(corners)!=margin(old,new,ratio,up):
            raise ValueError("The worst-box decision disagrees with exact corner enumeration")


def headroom(old,new,resource_set,ratio):
    # All selected resources have the same relative time inflation.
    base=margin(old,new,ratio,{})
    loss=sum(new.get(k,0)-ratio*old.get(k,0) for k in resource_set)
    if base<0:
        return 0.0
    if loss<=0:
        return None
    return float(base/loss)


def gate_curve(row,span):
    """An admitted fixed route must meet the loss limit at every possible exit."""
    if len(row["baseline"])==1:
        return None
    old=row["baseline"]
    new=[x+Counter(extra_control=row["gate_extra_ticks"]) for x in row["candidate"]]
    admit=None
    if margin(old[-1],new[-1],FIVE,span)>=0:
        unsafe=[j for j,(a,b) in enumerate(zip(old,new,strict=True))
                if margin(a,b,LOSS_LIMIT,span)<0]
        admit=max(unsafe,default=-1)+1
    suffix_pref=[j for j,(a,b) in enumerate(zip(old,new,strict=True))
                 if margin(a,b,FIVE,span)<0]
    all_five=max(suffix_pref,default=-1)+1
    return dict(minimum_floor_to_admit=admit,minimum_floor_for_all_five=
                all_five if all_five<len(old) else None)


def measure(row):
    old=row["baseline"][-1]
    new=row["candidate"][-1]+Counter(extra_control=row["gate_extra_ticks"])
    budget=margin(old,new,FIVE,{})
    slopes={k:float((new.get(k,0)-FIVE*old.get(k,0))/MS) for k in RESOURCE_BOX}
    stress=[]
    for p,l in product(PERCENTAGES,repeat=2):
        ext={PIM:Fraction(p,100),LINK:Fraction(l,100)}
        check_box(old,new,ext)
        remaining=margin(old,new,FIVE,ext)
        gate=gate_curve(row,ext)
        stress.append(dict(pim_compute_upper_slower_pct=p,decode_link_upper_slower_pct=l,
                           worst_five_percent_margin_ms=float(remaining/MS),
                           certifies_five_at_cap=remaining>=0,
                           protects_one_percent_at_cap=margin(old,new,LOSS_LIMIT,ext)>=0,
                           stop_gate=gate))
    classes={k:[k] for k in RESOURCE_BOX}
    classes["both_same_scale"]=RESOURCE_BOX
    factors={tag:headroom(old,new,keys,FIVE) for tag,keys in classes.items()}
    return dict(model=row["model"],shape=row["shape"],case=row["case"],steps=row["steps"],
                evidence=row["evidence"],old_components_ticks=dict(old),new_components_ticks=dict(new),
                nominal_whole_request_gain_pct=100*(1-sum(new.values())/sum(old.values())),
                added_stop_gate_control_ticks=row["gate_extra_ticks"],
                nominal_five_pct_headroom_ms=float(budget/MS),
                extra_serial_wait_per_position_us=float(budget/MS*1000/row["steps"]),
                allowed_time_inflation_factor_minus_one=factors,
                five_pct_margin_loss_ms_per_100pct_inflation=slopes,scenarios=stress)


def main(destination):
    curves=gpt_curves()+llama_cases()
    report=dict(status="passed",case_reports=[measure(r) for r in curves],
                evidence_scope="Affine serial time perturbation on both arms of a closed full numerical ledger. No device load was injected.",
                group_definition="PIM kernel and recurring decode transfer/sync. Cold layout is a separate charge and held fixed.",
                comparison_rule="Share the multiplier on old and new on the same physical resource. It may vary independently for each of the two resources.",
                gate_rule="Require final margin >=0 at the 5% target and no reachable common-stop prefix worse than 1% for GPT-2.",
                measurement_note="Factor ranges are stress scenarios, not confidence intervals from the native sample.")
    if destination is not None:
        destination.mkdir()
        with (destination/"phase-uncertainty.json").open("x") as stream:
            json.dump(report,stream,indent=2)
            stream.write("\n")
        with (destination/"phase-uncertainty.csv").open("x",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("model","shape","case","pim_compute_upper_slower_pct","decode_link_upper_slower_pct",
                             "worst_five_percent_margin_ms","certifies_five_at_cap","protects_one_percent_at_cap",
                             "minimum_floor_to_admit","minimum_floor_for_all_five"))
            for cell in report["case_reports"]:
                for s in cell["scenarios"]:
                    prefix=[cell[k] for k in ("model","shape","case")]
                    values=[s[k] for k in ("pim_compute_upper_slower_pct","decode_link_upper_slower_pct",
                                          "worst_five_percent_margin_ms","certifies_five_at_cap",
                                          "protects_one_percent_at_cap")]
                    gate=s["stop_gate"] or {}
                    writer.writerow(prefix+values+[gate.get(k) for k in ("minimum_floor_to_admit","minimum_floor_for_all_five")])
    for row in report["case_reports"]:
        print(row["model"],row["case"],row["nominal_five_pct_headroom_ms"],
              row["allowed_time_inflation_factor_minus_one"])
        print([r for r in row["scenarios"] if r["pim_compute_upper_slower_pct"]==r["decode_link_upper_slower_pct"]])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    main(parser.parse_args().out)
