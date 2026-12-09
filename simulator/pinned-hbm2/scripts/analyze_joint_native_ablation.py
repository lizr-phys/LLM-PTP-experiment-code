#!/usr/bin/env python3
"""Verify four live native decode arms with a common, fully maintained KV path."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_active_reproduction import compare, live, records


ARMS = {
    "full": ("atu_forward", "algorithm1_subtract", "migrate"),
    "no_a": ("dla", "algorithm1_subtract", "migrate"),
    "no_b": ("atu_forward", "static", "migrate"),
    "no_c": ("atu_forward", "algorithm1_subtract", "fixed"),
}


def aggregate_bank(rows):
    return dict(
        writes=sum(int(row["writes"]) for row in rows),
        row_conflicts=sum(int(row["row_conflicts"]) for row in rows),
        row_hits=sum(int(row["row_hits"]) for row in rows),
        peak_channel=max(int(row["peak_channel"]) for row in rows),
    )


def analyze(study,cohort):
    result = {"arms": {}, "numerical": {}, "comparisons": {}}
    manifests = {}
    paths = {}
    base = None
    for arm, (frontend, feedback, key_layout) in ARMS.items():
        prefix = "joint-prefix-" if cohort == "prefix" else (
            "joint-" if arm == "no_c" else "joint-overlap-")
        path = study / (prefix + arm.replace("_", "-") + "-s768-o16")
        paths[arm] = path
        manifest = json.loads((path/"manifest.json").read_text())
        manifests[arm] = manifest
        if (manifest["frontend"],manifest["feedback"]["rule"],manifest["key_layout"]) != (
                frontend, feedback, key_layout):
            raise ValueError(f"Arm switches disagree at {path}")
        proof = json.loads((path/"key-remap-validation.json").read_text())
        if arm != "no_c" and (proof["verified_layers"] != 12 or proof["commit_after_step"] is None):
            raise ValueError("Native K migration is incomplete")
        if base is None:
            base = manifest
        else:
            for key in ("workload","weights_sha256","source","output_path"):
                if manifest[key] != base[key]:
                    raise ValueError(f"Control {key} differs in {arm}")
            if manifest["feedback"]["window"] != base["feedback"]["window"]:
                raise ValueError("Feedback windows differ")
        measured = live(path)
        tick_hz = measured["tick_hz"]
        measured["decode_ms"] = measured["decode_ticks"] / tick_hz * 1e3
        measured["step_us"] = measured["decode_ticks"] / tick_hz / measured["steps"] * 1e6
        measured["per_output_token_us"] = measured["step_us"] / measured["batch"]
        measured["throughput_tokens_per_s"] = (
            measured["batch"] * measured["steps"] * tick_hz / measured["decode_ticks"])
        durations = np.asarray([int(row["duration_ticks"]) for row in records(path/"tokens.csv")])
        measured["p99_step_us_higher"] = float(np.quantile(durations,.99,method="higher")) / tick_hz * 1e6
        measured["max_step_us"] = int(durations.max()) / tick_hz * 1e6
        measured["c_validation"] = proof
        if arm != "no_c":
            if manifest.get("copy_overlap") != "gpu-tail":
                raise ValueError("A migrated arm did not use the measured GPU-only suffix")
            windows = proof["background_windows"]
            raw_background = records(path/"key-background-events.csv")
            native = sum(int(row["duration_ticks"]) for row in raw_background)
            hidden = sum(row["hidden_ticks"] for row in windows)
            exposed = sum(row["exposed_ticks"] for row in windows)
            if native != proof["background_ticks"] or native != hidden+exposed:
                raise ValueError("Native/background/hidden/exposed ledgers disagree")
            foreground = records(path/"operators.csv")
            for window in windows:
                start,end = window["start_tick"],window["gpu_end_tick"]
                suffix = [r for r in foreground if r["phase"]=="decode"
                          and int(r["start_tick"])>=start and int(r["end_tick"])<=end]
                if not suffix or any(r["category"]!="gpu_compute" for r in suffix):
                    raise ValueError("A background copy overlaps a non-GPU suffix resource")
            actual_exposed = sum(int(row["duration_ticks"]) for row in foreground
                                 if row["category"]=="remap_exposed")
            if exposed != actual_exposed:
                raise ValueError("Critical-path background exposure does not close")
        measured["exclusive_ms"] = {key: val/tick_hz*1e3
                                    for key,val in measured["exclusive_categories"].items()}
        if measured["placement"] != {"pim": 12, "gpu": 12}:
            raise ValueError("The paired natural route changed")
        banks = records(path/"key-bank-events.csv")
        foreground = [row for row in banks if row["phase"]=="foreground_k"]
        if len(foreground) != 12*measured["steps"]:
            raise ValueError("K bank receipts do not cover every layer and step")
        measured["k_bank_all"] = aggregate_bank(foreground)
        cutoff = json.loads((paths["full"]/"key-remap-validation.json").read_text())["commit_after_step"]
        measured["k_bank_post_commit"] = aggregate_bank([row for row in foreground
                                                         if int(row["step"])>cutoff])
        feedback_rows = records(path/"feedback.csv") if (path/"feedback.csv").exists() else []
        if feedback_rows:
            measured["feedback_bounds"] = dict(
                eta_min=min(float(row["eta_after"]) for row in feedback_rows),
                eta_max=max(float(row["eta_after"]) for row in feedback_rows),
                abs_correction_ticks=max(abs(float(row["corrected_incentive_ticks"])
                                             -float(row["static_incentive_ticks"]))
                                         for row in feedback_rows),
                min_abs_static_incentive_ticks=min(abs(float(row["static_incentive_ticks"]))
                                                    for row in feedback_rows),
                switches=sum(row["resource"]=="gpu" for row in feedback_rows),
            )
        if feedback_rows:
            placement=json.loads((path/"placement.json").read_text())
            scale=len(placement["plan"])*placement["horizon"]
            normalized=[float(row["static_incentive_ticks"])/scale
                        -float(row["predicted_pim_ticks"])*(float(row["eta_before"])-1)
                        for row in feedback_rows]
            measured["feedback_scope_diagnostic"]=dict(
                total_to_call_scale=scale,
                aggregate_score_min_call_threshold_eta=min(
                    1+float(row["static_incentive_ticks"])/scale/float(row["predicted_pim_ticks"])
                    for row in feedback_rows),
                normalized_per_call_decisions_all_pim=all(value>0 for value in normalized),
                scope="Arithmetic diagnostic on the same trace, not another executed policy.")
        result["arms"][arm] = measured
    for arm in ("no_a","no_b","no_c"):
        numerical = compare(paths["full"], paths[arm],16)
        if not numerical["bitwise_all"]:
            raise ValueError(f"A controlled arm changed outputs at {arm}")
        result["numerical"][arm] = numerical
        full, disabled = result["arms"]["full"], result["arms"][arm]
        result["comparisons"][arm] = dict(
            disabled_over_full=disabled["decode_ticks"]/full["decode_ticks"],
            full_latency_reduction_percent=100*(disabled["decode_ticks"]-full["decode_ticks"])
                                                    /disabled["decode_ticks"],
            full_p99_reduction_percent=100*(disabled["p99_step_us_higher"]-full["p99_step_us_higher"])
                                                /disabled["p99_step_us_higher"],
        )
    result["scope"] = (
        "Native full autoregressive B8 GPT2 S768 O16. New user-authorized K slot layout. "
        "C copy, clear, shadow-table construction and publication overlap only a verified GPU-only suffix. "
        "Foreground shadow writes stay on the critical path and all background service is retained. "
        "Algorithm-1 subtract is an explicitly provisional manuscript interpretation. "
        "Effects are conditional on the other two mechanisms, interaction effects remain coupled. "
        "Native kernel intervals include overlapping GRF upload and MAC, thus their duration "
        "must not be added to standalone ingress timings.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cohort",choices=("overlap","prefix"),default="overlap")
    args = parser.parse_args()
    data = analyze(args.study.resolve(),args.cohort)
    with args.output.open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()

