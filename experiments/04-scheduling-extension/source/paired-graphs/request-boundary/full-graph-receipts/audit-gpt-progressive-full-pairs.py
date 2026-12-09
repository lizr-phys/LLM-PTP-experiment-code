"""Reprice completed progressive GPT-2 graphs with the measured host action lookup."""
from argparse import ArgumentParser
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/"gpt-progressive-prefix"
RATE = 1_200_000_000_000


def load(path):
    return json.loads(path.read_text())


def audit(case, charge_ns):
    exit = ROOT/f"input-{case}.exit"
    if not exit.exists():
        return dict(case=case,status="pending")
    if exit.read_text().strip() != "0":
        raise ValueError(f"Full staged pair {case} failed")
    source = ROOT/f"numeric-input-{case}"
    result = load(source/"comparison.json")
    records = [json.loads(line) for line in (source/"graph.jsonl").read_text().splitlines()]
    prompt = load(HERE/"gpt-c512-r64"/f"input-{case}"/"comparison.json")["prompt_ticks"]
    dispatch = round(charge_ns*RATE/1e9)
    add = dispatch-result["charged_control_lookup_ticks"]
    if (result["status"] != "passed" or result["output_positions_per_arm"] != 1024
            or len(records)!=64 or result["eos_suppressed"] != 0):
        raise ValueError("Expected a completed task-matched unsuppressed staged graph")
    worst=0.
    carried=0
    old0=new0=sum(prompt.values())
    for i,row in enumerate(records,start=1):
        n = row["active_layers"]-carried
        if row["step"]!=i or n<0 or bool(n)!=bool(row["installation_gpu_phases"]):
            raise ValueError("Missing staged installation or step")
        pre = new0+dispatch+n*result["charged_layer_install_ticks"]
        after = row["staged_total_ticks"]+i*add
        old = row["original_total_ticks"]
        if pre > after or (not 0 <= row["active_layers"] <= 12):
            raise ValueError("Invalid staged cumulative ledger")
        worst=max(worst,pre/old0-1,after/old-1)
        old0,new0,carried=old,after,row["active_layers"]
    expect = load(ROOT/"optimized-control-microbench.json")["known_plan_repriced"]["action_lookup"]
    reduced=1-new0/old0
    if not (abs(worst-expect["worst_stop_regression"])<1e-12
            and abs(reduced-expect["final_reduction"])<1e-12 and carried==12):
        raise ValueError("Numerical route price and compiled action price disagree")
    return dict(case=case,status="passed",full_layers=12,completed_output_positions=1024,
                old_ms=old0*1e3/RATE,new_ms=new0*1e3/RATE,reduction=reduced,
                worst_stop_regression=worst,quality_matching_positions=result["equal_positions"],
                quality_matching_sequences=result["equal_sequences"],
                numeric_runtime_separately_priced=True)


def main(out):
    profile = load(ROOT/"optimized-control-microbench.json")
    charge=profile["conservative_charges_ns"]["action_lookup"]
    rows=[audit(case,charge) for case in (1,2)]
    result=dict(status="passed" if all(r["status"]=="passed" for r in rows) else "pending",
                scope="Full GPT-2 staged numerical graphs, sampled device timing and measured combined host action pricing",
                cpu_charge_ns=charge,paired_results=rows)
    if out is not None:
        with out.open("x") as stream:
            json.dump(result,stream,indent=2)
            stream.write("\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    main(parser.parse_args().out)
