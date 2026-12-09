"""Anchor full-graph prefix projections to three real native path receipts."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, read_profiles


def load():
    path=Path(__file__).with_name("choose-dual-prefix.py")
    spec=importlib.util.spec_from_file_location("dual_model",path)
    if spec is None or spec.loader is None:
        raise ValueError("Projection equations are unavailable")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def main():
    local=Path(__file__).resolve().parent
    hw=Hardware(HARDWARE)
    measured=json.loads((local/"frozen-kv-b16-c480.json").read_text())
    if measured["status"]!="passed" or measured["pim_checks"]!=6:
        raise ValueError("A prefix receipt lacks numerical verification")
    model,b,c=(measured[k] for k in ("model","batch","initial_context"))
    spec=SPECS[model]
    dual=load()
    canonical=measured["rows"][0]["canonical_kv_ticks"]
    residual=[]
    for row in measured["rows"]:
        s,t=row["context"],row["tail"]
        if s!=measured["read_only_prefix"]+t or row["canonical_kv_ticks"]!=canonical:
            raise ValueError("Invalid context or KV maintenance accounting")
        actual=row["serial_split_ticks"]
        if sum(row["split_parts"].values())!=actual:
            raise ValueError("The native path does not close")
        extras=sum(dual.tail_cost(hw,spec,b,s,t,op) for op in NAMES)
        residual.append(actual-canonical-extras)
    # Compare against the largest exposed prefix service among the three
    # samples. Future load can still leave this empirical envelope.
    archived=read_profiles(local/"native-gpt-combined-training")[(model,b,c)]
    held=read_profiles(local/"native-gpt-combined-holdout")[(model,b,c)]
    cap=max(archived)
    if any(held[k]["seed"]==archived[k]["seed"] for k in archived):
        raise ValueError("Repeated measurement seed")
    with (local/"gpt-b16-full/paper-ema/tokens.csv").open(newline="") as stream:
        ema=[int(row["duration_ticks"]) for row in csv.DictReader(stream)]
    runs=[]
    for tokens in (32,40,64,100,200,400):
        base=0
        old=0
        kin=max(residual)
        path=0
        common=0
        for j in range(tokens):
            s=c+j
            g=tuple((dual.prefix.gpu_scores if op=="AS" else dual.prefix.gpu_values)
                    (hw,spec,b,s).upper_ticks for op in NAMES)
            shared=gpu_common(hw,spec,b,s,canonical)
            common+=shared
            base+=shared+spec.layers*sum(g)
            # Relax the reference to any measured whole-operator layout that
            # fits, with perfect information and free changes of residency.
            best=(min(gpu,*[p[op].pim+p[op].mirror for k,p in held.items() if k>=s])
                  for op,gpu in zip(NAMES,g,strict=True))
            old+=shared+spec.layers*sum(best)
            path+=spec.layers*(kin+sum(dual.tail_cost(hw,spec,b,s,j+1,op) for op in NAMES))
        setup=spec.layers*measured["initialization_ticks"]
        total=common+path+setup
        picked=dual.select(hw,spec,b,c,archived,tokens,True,())
        tuned=dual.estimate(hw,spec,b,c,tokens,picked,held,True)
        record=dict(tokens=tokens,projected_gpu_ticks=base,projected_candidate_ticks=total,
                    ratio_vs_gpu=base/total,ratio_vs_whole_oracle_free_setup=old/total,
                    ratio_vs_fair_tuned_whole_with_setup=tuned/total)
        if tokens==len(ema):
            record.update(actual_original_graph_ticks=sum(ema),
                          ratio_vs_actual_ema_graph_approx=sum(ema)/total,
                          baseline_graph_prediction_error=base/sum(ema)-1)
        runs.append(record)
    print(json.dumps(dict(scope="Measured representative PIM phases at 3 real endpoints with full GPU graph projection",
                          empirical_old_prefix_ticks=residual,capacities=sorted(held),
                          ns_per_tick=1e9/hw.tick_hz,cases=runs),indent=2))


if __name__=="__main__":
    main()
