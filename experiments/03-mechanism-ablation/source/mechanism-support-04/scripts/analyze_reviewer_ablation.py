#!/usr/bin/env python3
"""Validate paired reviewer ablations and report conditional mechanism effects."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from prepare_reviewer_ablation_profiles import ROOT, read, sha


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equal_arrays(left, right, prefix=None):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        result = {}
        for name in a.files:
            first = a[name]
            second = b[name]
            if prefix is not None:
                if name in ("tokens", "logits", "hidden"):
                    second = second[:prefix]
                if name in ("key", "value"):
                    second = second[..., :first.shape[-2], :]
            result[name] = first.shape == second.shape and first.dtype == second.dtype \
                and first.tobytes() == second.tobytes()
    return result


def routes(directory):
    return tuple(tuple(row[key] for key in ("token", "layer", "operator", "context", "resource"))
                 for row in read_csv(directory / "decisions.csv"))


def contiguous(events, start, end):
    cursor = start
    for event in events:
        if cursor != int(event["start_tick"]) or int(event["duration_ticks"]) < 0:
            raise ValueError("Event gap, overlap or negative duration")
        cursor += int(event["duration_ticks"])
        if cursor != int(event["end_tick"]):
            raise ValueError("Incorrect event duration")
    if cursor != end:
        raise ValueError("Phase total differs from recorded boundary")


def check_case(directory, result, receipt, plan_path):
    if receipt["exit_code"] or receipt["plan_sha256"] != sha(plan_path):
        raise ValueError(f"Failed or mismatched receipt for {directory}")
    if any(sha(path) != expected for path, expected in receipt["artifacts"].items()):
        raise ValueError(f"Evidence changed in {directory}")
    if result["numerical_sha256"] != sha(directory / "numerical.npz"):
        raise ValueError("Numerical data changed")
    ticks = result["timing"]
    events = read_csv(directory / "operators.csv")
    contiguous(events, 0, ticks["end_tick"])
    dec = [row for row in events if row["phase"] == "decode"]
    contiguous(dec, ticks["start_tick"], ticks["end_tick"])
    before_decode = result["prefill_ticks"] + result["initialization_ticks"]
    if before_decode != ticks["start_tick"]:
        raise ValueError("Lost prefill or initialization work")
    parts = Counter()
    for e in dec:
        parts[e["category"]] += int(e["duration_ticks"])
    if sum(parts.values()) != ticks["simulated_ticks"]:
        raise ValueError("Decode events do not close")
    args = result["arm"]
    output = result["output_length"]
    attention_calls = output * 12 * 2
    ds = read_csv(directory / "decisions.csv")
    keys = {(int(row["token"]), int(row["layer"]), row["operator"]) for row in ds}
    if len(ds) != attention_calls or len(keys) != attention_calls:
        raise ValueError("Missing or duplicated attention decision")
    samples = Counter()
    for decision in ds:
        key = (decision["layer"], decision["operator"])
        samples[key] += int(args["B"] and decision["resource"] == "pim")
        expect = "pim" if float(decision["eta_before"]) * \
            float(decision["predicted_pim_ticks"]) < int(decision["gpu_ticks"]) else "gpu"
        if decision["resource"] != expect or int(decision["observations"]) != samples[key]:
            raise ValueError("Incorrect resource or future observation")
    pim = sum(row["resource"] == "pim" for row in ds)
    if (result["checks"].get("packed_pim_bitwise", 0) != pim or
            result["checks"].get("packed_input_bitwise", 0) != pim or
            result["checks"]["kv_masked_and_logical"] != attention_calls):
        raise ValueError("Missing packed input, MAC or KV verification")
    sampler = [row for row in dec if row["name"] == "argmax"]
    if len(sampler) != output or any(int(x["write_bytes"]) != result["batch"] * 8 for x in sampler):
        raise ValueError("Incorrect sampler accounting")
    feedback_work = [row for row in dec if row["name"].endswith(".feedback")]
    if len(feedback_work) != sum(samples.values()):
        raise ValueError("Missing feedback overhead")
    decode_names = Counter((int(row["token"]), int(row["layer"]), row["name"]) for row in dec)
    gpu_branches = {"attention_scores": "as", "attention_values": "av"}
    for row in ds:
        token, layer, operator = int(row["token"]), int(row["layer"]), row["operator"]
        prefix = gpu_branches[operator]
        gpu_calls = decode_names[(token, layer, operator)]
        kernel_calls = decode_names[(token, layer, prefix+".kernel")]
        if (gpu_calls, kernel_calls) != ((1,0) if row["resource"]=="gpu" else (0,1)):
            raise ValueError("Recorded placement does not match the executed event path")
    fixture = result["fixture"]
    if not fixture["frame_check"]["channel_bank_column_preserved"]:
        raise ValueError("Exploratory fixture changed target scope")
    if fixture["completed_migrations"] != args["C"]:
        raise ValueError("Unexpected mapping generation")
    c_ticks = sum(result["migration_ticks"].values())
    if c_ticks != sum(parts[key] for key in ("remap_build", "remap_sync", "migration", "shadow_update")):
        raise ValueError("Migration cost counted incompletely or twice")
    t_ms = ticks["simulated_seconds"] * 1000
    return dict(
        batch=result["batch"], arm=args["id"].split("-", 1)[1],
        A=args["A"], B=args["B"], C=args["C"], prediction_bias=args["bias"],
        decode_ms=t_ms, per_step_ms=t_ms/output,
        amortized_token_ms=t_ms/(output*result["batch"]),
        throughput_tokens_s=output*result["batch"]/ticks["simulated_seconds"],
        initialization_ms=result["initialization_ticks"] / ticks["tick_hz"] * 1000,
        prefill_ms=result["prefill_ticks"] / ticks["tick_hz"] * 1000,
        pim_calls=pim, gpu_calls=attention_calls-pim, feedback_samples=sum(samples.values()),
        feedback_updates=sum(max(int(x["updates"]) for x in ds
                                 if (x["layer"], x["operator"]) == key)
                             for key in samples),
        changed_from_prior=sum(row["resource"] != row["uncorrected_resource"] for row in ds),
        post_switch_pim_reads=result["routed_PIM_reads_by_generation"].get("1", 0),
        c_copy_read_bytes=result["migration_work"].get("migration_read_bytes", 0),
        c_copy_write_bytes=result["migration_work"].get("migration_write_bytes", 0),
        c_mirror_write_bytes=result["migration_work"].get("mirror_write_bytes", 0),
        c_lookup_calls=result["migration_work"].get("sram_lookups", 0),
        c_cost_us=c_ticks / ticks["tick_hz"] * 1e6,
        excess_us=sum(int(x["offline_excess_ticks"]) for x in ds)/ticks["tick_hz"]*1e6,
        standalone_prep_ms=sum(parts[key] for key in ("atu", "dla"))/ticks["tick_hz"]*1000,
        gpu_compute_ms=parts["gpu_compute"]/ticks["tick_hz"]*1000,
        fused_output_ms=parts["fused_output"]/ticks["tick_hz"]*1000,
        fused_merge_ms=parts["fused_merge"]/ticks["tick_hz"]*1000,
        pim_kernel_upload_ms=parts["pim_compute"]/ticks["tick_hz"]*1000,
        transfer_ms=parts["transfer"]/ticks["tick_hz"]*1000,
        sync_ms=parts["sync"]/ticks["tick_hz"]*1000,
        canonical_kv_ms=parts["kv_update"]/ticks["tick_hz"]*1000,
        scheduler_ms=parts["scheduler"]/ticks["tick_hz"]*1000,
        source=str(directory),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    s = args.study
    before = read(s / "before.json")
    for path, expected in before["protected_sha256"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Earlier source or report changed: {path}")
    rows, contrasts, numerical_checks = [], [], []
    condition_results = {}
    for condition in ("main", "stress"):
        campaign = s / (condition + "-01")
        plan = read(campaign / "plan.json")
        results = {}
        tables = {}
        for arm in plan["arms"]:
            case = campaign / "cases" / arm["id"]
            result = read(case / "result.json")
            receipt = read(campaign / (arm["id"]+"-execution.json"))
            row = check_case(case, result, receipt, campaign / "plan.json")
            row["condition"] = condition
            rows.append(row)
            tables[arm["id"]] = row
            results[arm["id"]] = result
        condition_results[condition] = results
        for batch in sorted(set(arm["batch"] for arm in plan["arms"])):
            key = f"b{batch}-"
            names = ("static-dla", "atu", "atu-feedback", "atu-remap", "full")
            cases = {name: Path(tables[key+name]["source"]) for name in names}
            anchor = results[key+"atu"]
            for name in names:
                candidate = results[key+name]
                for field in ("model", "batch", "seed", "weights_sha256", "input_length",
                              "output_length", "precision", "pim_kv_capacity", "hardware_sha256",
                              "profiles_sha256", "capacity", "prefill_ticks"):
                    if candidate[field] != anchor[field]:
                        raise ValueError(f"Confounded {field} at {name}")
                if candidate["prefix"]["sha256"] != anchor["prefix"]["sha256"]:
                    raise ValueError("Different initial K/V cache")
            comparisons = (
                ("A, same placement", "static-dla", "atu", True),
                ("B with A", "atu", "atu-feedback", False),
                ("C with A", "atu", "atu-remap", True),
                ("B with A and C", "atu-remap", "full", False),
                ("C with A and B", "atu-feedback", "full", True),
                ("Complete prototype", "static-dla", "full", False),
            )
            for effect, left, right, route_required in comparisons:
                common_route = routes(cases[left]) == routes(cases[right])
                if route_required and not common_route:
                    raise ValueError(f"Placement changed in {effect}")
                eq = equal_arrays(cases[left] / "numerical.npz", cases[right] / "numerical.npz")
                if common_route and not all(eq.values()):
                    raise ValueError(f"Bitwise mismatch on identical precision routes for {effect}")
                numerical_checks.append(dict(
                    condition=condition, batch=batch, effect=effect, same_route=common_route,
                    arrays=eq, scope="Identical routes require all-array bitwise equality."
                    " Changed GPU/PIM placement uses the verified precision-specific arithmetic.",
                ))
                start, end = tables[key+left], tables[key+right]
                before_ms, after_ms = start["decode_ms"], end["decode_ms"]
                with_init_before = before_ms + start["initialization_ms"]
                with_init_after = after_ms + end["initialization_ms"]
                contrasts.append(dict(
                    condition=condition, batch=batch, mechanism=effect,
                    baseline=left, treatment=right, baseline_ms=before_ms,
                    treatment_ms=after_ms, saving_us=(before_ms-after_ms)*1000,
                    saving_percent=(before_ms-after_ms)/before_ms*100,
                    speedup=before_ms/after_ms,
                    request_saving_percent=(with_init_before-with_init_after) /
                    (with_init_before+start["prefill_ms"])*100,
                    same_route=common_route, tokens_identical=eq["tokens"],
                ))
            if key+"original-atu" in tables:
                older = Path(tables[key+"original-atu"]["source"])
                check = equal_arrays(older/"numerical.npz", cases["atu"]/"numerical.npz")
                if routes(older) != routes(cases["atu"]) or not all(check.values()):
                    raise ValueError("ATU implementation revision altered the functional work")
                numerical_checks.append(dict(condition=condition,batch=batch,
                                             effect="Original vs streamed ATU", arrays=check))
            base = tables[key+"atu"]["decode_ms"]
            b_only = tables[key+"atu-feedback"]["decode_ms"]
            c_only = tables[key+"atu-remap"]["decode_ms"]
            full = tables[key+"full"]["decode_ms"]
            interaction = full - b_only - c_only + base
            condition_results[condition][key+"B_C_interaction_us"] = interaction*1000
            if condition == "main":
                first = s / "qualification-02/cases" / (key+("full-stress" if batch==8 else "atu"))
                comparison_case = (s/"stress-01/cases/b8-full") if batch==8 else cases["atu"]
                checks = equal_arrays(first/"numerical.npz", comparison_case/"numerical.npz", 3)
                if not all(checks.values()):
                    raise ValueError("Reused prefix differs from fresh full prefill")
                numerical_checks.append(dict(condition=condition, batch=batch,
                                             effect="fresh vs reused prefix", arrays=checks))
    args.output.mkdir(exist_ok=False)
    write_csv(args.output / "arms.csv", rows)
    write_csv(args.output / "effects.csv", contrasts)
    report = dict(status="validated_reviewer_requested_prototype_groups",
                  cases=len(rows), original_files_verified=len(before["protected_sha256"]),
                  pair_checks=numerical_checks,
                  interaction_us={condition:{k:v for k,v in items.items() if k.endswith("_us")}
                                  for condition,items in condition_results.items()},
                  full_model_arms=True, pure_resource_timing=True,
                  formal_benefits_ready=False, user_C_layout_pending=True,
                  statistics="Deterministic paired simulation. No run-to-run sampling interval.",
                  limitations=["The ATU properties remain provisional and area/frequency are unmeasured.",
                               "B uses the declared per-call timing correction prototype.",
                               "C measures a bank-preserving one-grain migration and its cost."],
                  source= str(s))
    (args.output / "validation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["status"], report["cases"], "cases", len(numerical_checks), "paired checks", flush=True)


if __name__ == "__main__":
    main()
