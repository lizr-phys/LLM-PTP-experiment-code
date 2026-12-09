#!/usr/bin/env python3
"""Compare same-prefix layouts; do not infer imbalance from context growth alone."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import read_json,dump_json,write_csv,onset,sha
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--default",required=True);p.add_argument("--balanced",required=True)
    p.add_argument("--threshold",type=float,default=.05)
    p.add_argument("--consecutive",type=int,default=3)
    p.add_argument("--output-dir",required=True);a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    paths=[(ROOT/v).resolve() for v in (a.default,a.balanced,a.output_dir)]
    if any(not v.is_relative_to(ROOT) for v in paths):p.error("Stay inside PAISE")
    default,balanced,out=paths
    left=read_json(default/"result.json");right=read_json(balanced/"result.json")
    for key in ("model","hardware","contexts","sampled_layers","source_capture_sha256","source_numerical_sha256"):
        if left[key]!=right[key]:p.error("Unmatched comparison: "+key)
    if left["layout"]!="default" or right["layout"]!="balanced":p.error("Layout arguments reversed")
    actual=np.load(default/"numerical.npz");reference=np.load(balanced/"numerical.npz")
    bitwise=set(actual.files)==set(reference.files) and all(
        np.array_equal(actual[key].view(np.uint16),reference[key].view(np.uint16)) for key in actual.files)
    if not bitwise:raise RuntimeError("Layout alternatives produce different numerical outputs")
    out.mkdir(parents=True,exist_ok=False)
    rows=[];full=[]
    for x,y in zip(left["measurements"],right["measurements"]):
        row=dict(context_length=x["context_length"],model=left["model"],
            static_pim_service_ticks=x["pim_service_ticks"],balanced_pim_service_ticks=y["pim_service_ticks"],
            slowdown=(x["pim_service_ticks"]-y["pim_service_ticks"])/y["pim_service_ticks"],
            static_adaptation_ticks=x["gpu_adaptation_ticks"],balanced_adaptation_ticks=y["gpu_adaptation_ticks"],
            static_k_imbalance=x["k_valid_byte_imbalance"],balanced_k_imbalance=y["k_valid_byte_imbalance"],
            static_v_imbalance=x["v_valid_byte_imbalance"],balanced_v_imbalance=y["v_valid_byte_imbalance"],
            static_k_update_imbalance=x["k_update_target_imbalance"],balanced_k_update_imbalance=y["k_update_target_imbalance"],
            static_v_update_imbalance=x["v_update_target_imbalance"],balanced_v_update_imbalance=y["v_update_target_imbalance"],
            tick_hz=x["tick_hz"],source_phase=x["causal_source_phase"],
            independent_fp16_bitwise_passed=True,layouts_bitwise_equal=True,
            full_layer_trace=x["full_layer_trace"],continuous_decode_member=x["continuous_decode_member"],
            source_decode_token=x["source_decode_token"],
            static_continuous_elapsed_ticks=x["continuous_decode_elapsed_ticks"],
            balanced_continuous_elapsed_ticks=y["continuous_decode_elapsed_ticks"])
        if x["full_layer_trace"]:
            row.update(static_trace_token_ticks=x["trace_conditioned_token_ticks"],
                balanced_trace_token_ticks=y["trace_conditioned_token_ticks"],
                trace_token_slowdown=(x["trace_conditioned_token_ticks"]-y["trace_conditioned_token_ticks"])/y["trace_conditioned_token_ticks"])
            full.append(dict(context_length=x["context_length"],slowdown=row["trace_token_slowdown"]))
        rows.append(row)
    continuous=[dict(context_length=row["context_length"],slowdown=row.get("trace_token_slowdown",row["slowdown"]))
                for row in rows if row["continuous_decode_member"]]
    continuous_hit=onset(continuous,a.threshold,a.consecutive)
    continuous_hit["continuous_token_onset_known"]=continuous_hit["observed"]
    if continuous_hit["observed"]:
        hit=next(row for row in rows if row["context_length"]==continuous_hit["first_sampled_context"])
        continuous_hit.update(source_decode_token=hit["source_decode_token"],
            static_elapsed_through_hit_ticks=hit["static_continuous_elapsed_ticks"],
            full_model_timing=left["full_layer_trace"])
    summary=dict(status="measured",model=left["model"],sampled_layers=left["sampled_layers"],
        numerical_bitwise_equal=True,pim_service_onset=onset(rows,a.threshold,a.consecutive),
        full_trace_token_onset=onset(full,a.threshold,a.consecutive) if full else None,
        continuous_decode_onset=continuous_hit,
        continuous_source_decode_checkpoints=len(continuous),
        sparse_prefix_onset_is_interval_censored=True,
        threshold_is_a_predeclared_diagnostic_not_a_target=True,
        reference="legal row/tile permutations at matched capacity and kernel geometry",
        costs="includes actual transfer/kernel/sync; GPU adaptation separately reported",
        no_online_remapping_performance_claim=True,
        comparison_scope="offline snapshots, not continuous dynamic allocation/fragmentation",
        source_sha256={str(path):sha(path/"result.json") for path in (default,balanced)})
    write_csv(out/"growth.csv",rows);dump_json(out/"summary.json",summary)
    print("M3_ANALYSIS",out,summary["pim_service_onset"])
if __name__=="__main__":main()
