"""Compute extra-cost tolerances from the sealed R32 receipts."""
import csv
import json
from pathlib import Path
import sys

PREVIOUS = Path("/home/lizr/projects/PAISE/results/scheduling-scale-20261122-3B8ksf")


def read(name):
    data = json.loads((PREVIOUS / name).read_text())
    if data["status"] != "passed":
        raise ValueError(f"Incomplete evidence: {name}")
    return data


def row(model, batch, context, plan, evidence, old_ms, new_ms, comparisons):
    gain = old_ms - new_ms
    target_margin = .95*old_ms - new_ms
    return dict(model=model, batch=batch, context=context, output_steps=32,
                emitted_tasks=batch*32, plan=plan, evidence=evidence,
                baseline_total_ms=old_ms, candidate_total_ms=new_ms,
                ratio=old_ms/new_ms, relative_latency_cut=gain/old_ms,
                differential_overhead_budget_for_5pct_ms=target_margin,
                differential_overhead_budget_for_break_even_ms=gain,
                queries_per_full_run=comparisons,
                allowance_for_5pct_per_candidate_query_us=target_margin*1000/comparisons,
                break_even_allowance_per_candidate_query_us=gain*1000/comparisons)


def main(destination):
    base = read("gpt-b16-full.audit.json")
    cold = base["arm_timings"]["candidate"]["measured_total_ms"]
    control = base["inputs"]["planner_ns"]/1e6
    old_gpt = base["arm_timings"]["paper-ema"]["measured_total_ms"]
    gpt_both = read("gpt-full-prefix-once.audit.json")
    llama = read("llama-prefix-audit.json")
    llama32, = [r for r in llama["results"] if r["tokens"] == 32]
    with (PREVIOUS / "capacity-control.csv").open(newline="") as stream:
        selector, = [r for r in csv.DictReader(stream) if r["case"] == "llama2_7b:B8:C1024:R32"]
    choose_ms = float(selector["control_ns_median"])/1e6
    rows = [
        row("gpt2_small",16,480,"compact AS","native PIM and GPU model; host selector added",
            old_gpt,cold+control,base["arm_timings"]["candidate"]["pim_checks"]),
        row("gpt2_small",16,480,"dual prefix","whole functional graph and native service replay",
            gpt_both["baseline_ms"],gpt_both["candidate_with_measured_control_ms"],12*32*2),
        row("llama2_7b",8,1024,"dual prefix","all-layer replay of representative native probes; selector median added",
            llama32["reference_cold_ms"],llama32["candidate_cold_ms"]+choose_ms,32*32*2),
    ]
    with destination.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for item in rows:
        print(f"{item['model']} {item['plan']} total {item['ratio']:.4f}×, "
              f"5% margin {item['differential_overhead_budget_for_5pct_ms']:.6f} ms, "
              f"break-even margin {item['differential_overhead_budget_for_break_even_ms']:.6f} ms")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

