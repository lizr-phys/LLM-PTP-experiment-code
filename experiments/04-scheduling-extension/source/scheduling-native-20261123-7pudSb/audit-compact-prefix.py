"""Audit the matched immutable-prefix sizing probe and update its full-graph forecast."""
import csv
import json
from pathlib import Path

BASE=Path("../scheduling-scale-20261122-3B8ksf")
FOLD_OLD=BASE/"frozen-kv-b8-c1024.json"
FOLD_NEW=Path("llama-prefix-1024.json")
ORIGINAL=BASE/"llama-prefix-audit.json"


def read(path):
    r=json.loads(path.read_text())
    if r["status"]!="passed":
        raise ValueError(path)
    return r


def main():
    old, new, audit = read(FOLD_OLD), read(FOLD_NEW), read(ORIGINAL)
    same = ("model","seed","batch","initial_context","read_only_prefix","tick_hz","pim_checks")
    if tuple(old[k] for k in same)!=tuple(new[k] for k in same) or old["pim_checks"]!=6:
        raise ValueError("Unmatched source run or incomplete native queries")
    rate = old["tick_hz"]
    rows = []
    for a,b in zip(old["rows"],new["rows"],strict=True):
        if (a["context"],a["tail"],a["canonical_kv_ticks"],a["full_gpu_attention_ticks"])!=(
                b["context"],b["tail"],b["canonical_kv_ticks"],b["full_gpu_attention_ticks"]):
            raise ValueError("Unmatched attention work")
        for r in (a,b):
            if sum(r["split_parts"].values())!=r["serial_split_ticks"]:
                raise ValueError("Incomplete native receipt")
        old_tick,new_tick=a["serial_split_ticks"],b["serial_split_ticks"]
        rows.append(dict(context=a["context"],tail=a["tail"],cap_reference=old["capacity"],
                         cap_candidate=new["capacity"],reference_ticks=old_tick,candidate_ticks=new_tick,
                         saved_ticks=old_tick-new_tick,attention_speedup=old_tick/new_tick,
                         matching_as_error=(a["as_max_error"]==b["as_max_error"]),
                         matching_av_error=(a["av_max_error"]==b["av_max_error"])))
    cold_save = old["initialization_ticks"]-new["initialization_ticks"]
    min_service_save = min(row["saved_ticks"] for row in rows)
    if cold_save<=0 or min_service_save<=0:
        raise ValueError("A smaller prepared prefix is not uniformly preferable at the measured points")
    projections = []
    for historical in audit["results"]:
        layers = 32
        steps = historical["tokens"]
        control_ms=.00426914453  # Median from sealed capacity-control.csv for B8 C1024 R32.
        adjusted_protocol = historical["candidate_cold_ms"]+control_ms
        new_total = adjusted_protocol-(cold_save+min_service_save*steps)*layers*1e3/rate
        baseline=historical["reference_cold_ms"]
        projections.append(dict(steps=steps,output_tokens=8*steps,old_ema_total_ms=baseline,
          previous_prefix_total_ms=adjusted_protocol,new_prefix_total_ms=new_total,
          ratio_vs_ema=baseline/new_total,latency_reduction_vs_ema=1-new_total/baseline,
          delta_budget_for_5pct_ms=.95*baseline-new_total))
    with Path("llama-compact-prefix.csv").open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(status="passed", scope="Three matched live PIM probes, single representative layer",
                tick_hz=rate, input_seed=new["seed"], native_checks_per_arm=6,
                old_setup_ms=old["initialization_ticks"]*1e3/rate,
                new_setup_ms=new["initialization_ticks"]*1e3/rate,
                setup_reduction=cold_save/old["initialization_ticks"],
                model_geometry=[new["batch"],new["initial_context"]],
                forecast_scope="All-layer replay using the minimum savings among three measured attention points",
                forecast_32_layers=projections)
    with Path("llama-compact-prefix-audit.json").open("x") as fp:
        json.dump(result,fp,indent=2)
        fp.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

