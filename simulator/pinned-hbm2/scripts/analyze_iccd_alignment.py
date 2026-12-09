#!/usr/bin/env python3
"""Analyze the aligned native experiment and the feedback eligibility boundary."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

from run_iccd_atu_ablation import inspect_case, read_json, sha256, write_json


def independent_cases(study, plan):
    candidates = defaultdict(list)
    for case in (study / "system-controls").iterdir():
        receipt_path = case / "execution.json"
        if not receipt_path.is_file() or read_json(receipt_path)["exit_code"] != 0:
            continue
        result, events, metrics = inspect_case(case, plan)
        if result["offload_policy"] != "auto":
            raise ValueError("System controls require independently selected placement")
        candidates[result["mode"]].append((case, result, events, metrics))
    if set(candidates) != {"paise", "gpu_only"} or any(
            len(cases) != 1 for cases in candidates.values()):
        raise ValueError("Expected one completed GPU-only run and one PAISE auto run")
    return {mode: cases[0] for mode, cases in candidates.items()}


def attention_times(events, native):
    names = {
        "as": "AS", "av": "AV",
    } if native else {"attention_scores": "AS", "attention_values": "AV"}
    times = Counter()
    for event in events:
        name = event["name"].partition(".")[0] if native else event["name"]
        if name in names:
            key = (int(event["token"]), int(event["layer"]), names[name])
            times[key] += int(event["duration_ticks"])
    return times


def feedback_boundary(atu, gpu, plan):
    pim_times = attention_times(atu, native=True)
    gpu_times = attention_times(gpu, native=False)
    if not pim_times or not pim_times.keys() <= gpu_times.keys():
        raise ValueError("AS/AV calls do not have matching token/layer coverage")
    report = {}
    for op in ("AS", "AV"):
        ratios = [ticks/gpu_times[key] for key, ticks in pim_times.items() if key[2] == op]
        report[op] = dict(calls=len(ratios), pim_faster=sum(ratio < 1 for ratio in ratios),
                          ratio_low=min(ratios), ratio_median=median(ratios),
                          ratio_high=max(ratios))
    return dict(
        ratios_pim_over_gpu=report,
        candidate_calls=len(pim_times),
        evaluation_scope=(
            "Per-call comparison of separate fixed routes. PIM timing is from "
            "the native ATU arm and includes preparation through output reduction. "
            "KV residence maintenance and changes to queue state are outside "
            "these per-call ratios. The comparison is retrospective."
        ),
        decode_steps=plan["output_length"],
        sampled_layers=plan.get("model_layers", 12),
        published_patent_window_example=16,
        used_prediction_bias=False,
        formal_feedback_rule="pending",
    )


def request_times(result):
    phases = Counter()
    for event in result["timing"]["components"]:
        phases[event["phase"]] += event["duration_ticks"]
    clock = result["timing"]["tick_hz"]
    startup = result["timing"]["start_tick"] - phases["prefill"] - phases["initialization"]
    if startup < 0:
        raise ValueError("Request boundary does not close")
    times = {key: 1000 * phases[key] / clock
             for key in ("prefill", "initialization", "decode")}
    # Native calibration happens before prefill and has no operator rows.
    times["pre_request_setup"] = 1000 * startup / clock
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--ingress-study", type=Path,
                        help="Separate shorter A probe using the same hardware and input")
    args = parser.parse_args()
    study = args.study.resolve()
    ingress_study = args.ingress_study.resolve() if args.ingress_study else study
    plan = read_json(study / "ingress-plan.json")
    ingress_plan = read_json(ingress_study / "ingress-plan.json")
    shared = ("model", "hardware", "weights_dir", "batch", "input_length", "seed", "kv_capacity")
    if any(plan[key] != ingress_plan[key] for key in shared):
        raise ValueError("System baseline and fixed-route probe use different inputs")
    ingress = read_json(ingress_study / "ingress-summary.json")
    controls = independent_cases(study, plan)
    gpu_path, gpu, gpu_events, gpu_metrics = controls["gpu_only"]
    paise_path, paise, paise_events, paise_metrics = controls["paise"]
    atu_path = ingress_study / "ingress/fixed-atu"
    atu, atu_events, atu_metrics = inspect_case(atu_path, ingress_plan)
    dla, _, dla_metrics = inspect_case(ingress_study / "ingress/fixed-dla", ingress_plan)
    weight_hashes = {value["weights_sha256"] for value in (gpu, paise, dla, atu)}
    if len(weight_hashes) != 1 or None in weight_hashes:
        raise ValueError("The four arms require the same pretrained checkpoint")
    with np.load(gpu_path / "numerical.npz", allow_pickle=False) as gpu_arrays, \
         np.load(paise_path / "numerical.npz", allow_pickle=False) as paise_arrays, \
         np.load(atu_path / "numerical.npz", allow_pickle=False) as atu_arrays:
        inputs_equal = (
            np.array_equal(gpu_arrays["prompt"], paise_arrays["prompt"]) and
            np.array_equal(gpu_arrays["prompt"], atu_arrays["prompt"])
        )
        if not inputs_equal:
            raise ValueError("Prompt mismatch")
        tokens_equal = np.array_equal(gpu_arrays["tokens"], paise_arrays["tokens"])
        pim_ops = Counter(e["name"] for e in paise_events if e["category"] == "pim_compute")
        if not pim_ops and not all(np.array_equal(gpu_arrays[key], paise_arrays[key])
                                   for key in ("tokens", "logits", "hidden", "k", "v")):
            raise ValueError("Two all-GPU routes yielded different numerical outputs")
    arms = [
        ("gpu_only", gpu, gpu_metrics), ("paise_local_auto", paise, paise_metrics),
        ("fixed_dla", dla, dla_metrics), ("fixed_atu", atu, atu_metrics),
    ]
    rows = []
    for arm, result, metrics in arms:
        phases = request_times(result)
        rows.append(dict(
            arm=arm, comparison=("ingress_pair" if arm.startswith("fixed") else "system_control"),
            layers=result["model"]["layers"], decode_steps=result["output_length"],
            decode_ms=metrics["decode_ms"],
            step_ms=metrics["step_ms"], amortized_token_ms=metrics["amortized_token_ms"],
            throughput_tokens_s=metrics["throughput_tokens_s"],
            prefill_ms=phases["prefill"], initialization_ms=phases["initialization"],
            request_ms=phases["prefill"] + phases["initialization"] + phases["decode"],
            pre_request_setup_ms=phases["pre_request_setup"], physical_pim_attention_calls=metrics["physical_pim_calls"],
        ))
    with (study / "aligned-results.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(study / "alignment-validation.json", dict(
        status="validated_local_anchor",
        system_workload={key: plan[key] for key in shared if key != "weights_dir"},
        ingress_workload=ingress["workload"], ingress_layers=ingress["executed_layers"],
        weights_sha256=weight_hashes.pop(),
        prompt_bitwise_equal=True, independent_baselines_token_equal=bool(tokens_equal),
        paise_pim_kernel_calls=dict(pim_ops),
        paise_static_plan=paise["plan"],
        system_baselines=dict(gpu_only=str(gpu_path), paise_local_auto=str(paise_path)),
        source_sha256=dict(gpu_only=gpu_metrics["source_sha256"],
                           paise_local_auto=paise_metrics["source_sha256"],
                           fixed_dla=dla_metrics["source_sha256"],
                           fixed_atu=atu_metrics["source_sha256"]),
        feedback=feedback_boundary(atu_events, gpu_events, ingress_plan),
        remapping=dict(status="waiting_for_user_layout", formal_bank_measured=False),
        paper_replication_verified=False,
        limits=(
            "The local auto implementation reconstructs PAISE's static decisions "
            "with locally calibrated coefficients. The fixed ingress pair "
            "isolates ATU. It is a different comparison from the system baselines."
        ),
        ingress_summary_sha256=sha256(ingress_study / "ingress-summary.json"),
    ))
    print(study / "alignment-validation.json")


if __name__ == "__main__":
    main()
