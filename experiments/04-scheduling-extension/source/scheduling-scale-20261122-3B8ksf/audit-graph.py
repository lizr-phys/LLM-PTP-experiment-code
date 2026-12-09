"""Check live decode completeness and match the execution ledgers before speedups."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def audit(folder):
    prep = read_json(folder/"inputs.json")
    arms = {}
    for arm in ("paper-ema","candidate"):
        path=folder/arm
        info=read_json(path/"result.json")
        expected=sum(info["batch"] for row in info["verified"] if row["complete"])
        if (info["decode_input_sha256"]!=prep["decode_input_sha256"]
                or expected!=info["batch"]*info["output_steps"]):
            raise ValueError("Different request input or incomplete output")
        phase="initialization"
        cursor=0
        totals=Counter()
        with (path/"operators.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["phase"]!=phase:
                    if phase!="initialization" or row["phase"]!="decode":
                        raise ValueError(f"Unexpected phase: {path}")
                    if cursor!=info["initialization_ticks"]:
                        raise ValueError("Initialization timing does not match")
                    phase="decode"
                if int(row["start_tick"])!=cursor or int(row["end_tick"])-cursor!=int(row["duration_ticks"]):
                    raise ValueError("Timing interval is missing or double counted")
                cursor=int(row["end_tick"])
                totals[phase,row["category"]] += int(row["duration_ticks"])
        if (cursor!=info["simulated_ticks"]+info["initialization_ticks"]
            or info["exclusive_intervals_sum_ticks"]!=info["simulated_ticks"]):
            raise ValueError("Total duration mismatch")
        tick_hz=info["tick_hz"]
        arms[arm]=dict(info)|dict(measured_total_ms=cursor/tick_hz*1000,
                                  warm_decode_ms=info["simulated_ticks"]/tick_hz*1000,
                                  ledger={f"{phase}/{cat}":ticks for (phase,cat),ticks in totals.items()})
    a,b=arms["paper-ema"],arms["candidate"]
    shared=("model","batch","context","output_steps","tick_hz","decode_input_sha256","verified")
    if any(a[k]!=b[k] for k in shared):
        raise ValueError("Runs do not represent the same work")
    if b["as_capacity"] and b["pim_checks"]==0:
        raise ValueError("The compact layout was never executed")
    return {"status":"passed","inputs":prep,
            "total_output_tokens":a["batch"]*a["output_steps"],
            "warm_speedup":a["warm_decode_ms"]/b["warm_decode_ms"],
            "cold_speedup":a["measured_total_ms"]/b["measured_total_ms"],
            "cold_speedup_with_candidate_host_admission_estimate":
                a["measured_total_ms"]/(b["measured_total_ms"]+prep["planner_ns"]/1e6),
            "argmax_identical":a["argmax_sequences"]==b["argmax_sequences"],
            "arm_timings":{name:{k:text[k] for k in ("warm_decode_ms","measured_total_ms",
                           "as_capacity","av_capacity","pim_checks","ledger")} for name,text in arms.items()}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    print(json.dumps(audit(args.output),indent=2))


if __name__=="__main__":
    main()
