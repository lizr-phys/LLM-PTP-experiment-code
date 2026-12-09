"""Verify the full native switch matrix against one common GPU-only ledger."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


TICK_HZ = 1_200_000_000_000
STEPS = 16
LAYERS = 12
BATCH = 8
PROMPT = 768
OLD_TAGS = {"100": "A", "110": "A+B", "101": "A+C", "011": "B+C", "111": "A+B+C"}
LABELS = {
    "gpu-only": "GPU-only", "paise": "PAISE rebuilt",
    "000": "All off", "100": "A only", "010": "B only", "001": "C only",
    "110": "A+B", "101": "A+C", "011": "B+C", "111": "LLM-PTP Full",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def hardware_hash(manifest):
    items = [h for name, h in manifest["files_sha256"].items()
             if Path(name).name == Path(manifest["workload"]["hardware"]).name]
    require(len(items) == 1, "Hardware configuration hash is not unique")
    return items[0]


def capture(group, path, expected, golden):
    manifest = read(path / "manifest.json")
    execution = read(path / "execution.json")
    result = read(path / "result.json")
    require(execution["exit_code"] == 0, f"{group}: unsuccessful execution")
    condition_keys = ("model", "hardware", "batch", "input_length", "output_length", "kv_capacity", "seed")
    require(all(manifest["workload"][k] == expected["workload"][k] for k in condition_keys),
            f"{group}: condition drift")
    require((manifest["source"], manifest["weights_sha256"], hardware_hash(manifest))
            == (expected["source"], expected["weights_sha256"], hardware_hash(expected)),
            f"{group}: input checkpoint, GPU config or weights drift")
    require(group in ("gpu-only", "paise") or manifest["variant"] == "auto", f"{group}: execution policy")
    gpu_only = group == "gpu-only"
    require((manifest["variant"] == "gpu_only") == gpu_only, f"{group}: unexpected GPU-only mode")

    timing = result["timing"]
    require(timing["tick_hz"] == TICK_HZ, f"{group}: wrong time unit")
    with (path / "tokens.csv").open(newline="") as stream:
        tokens = [{key: int(value) for key, value in step.items()} for step in csv.DictReader(stream)]
    require(tokens == timing["tokens"] and len(tokens) == STEPS, f"{group}: step ledger disagreement")
    require([step["token"] for step in tokens] == list(range(STEPS)), f"{group}: step order")
    require(tokens[0]["start_tick"] == timing["start_tick"] and tokens[-1]["end_tick"] == timing["end_tick"],
            f"{group}: ledger boundaries")
    require(all(step["end_tick"]-step["start_tick"] == step["duration_ticks"] > 0 for step in tokens),
            f"{group}: invalid duration")
    require(all(a["end_tick"] == b["start_tick"] for a, b in zip(tokens, tokens[1:])),
            f"{group}: a gap between steps")
    decode = sum(step["duration_ticks"] for step in tokens)
    require(decode == timing["simulated_ticks"] == timing["exclusive_intervals_sum_ticks"],
            f"{group}: decode accounting disagreement")
    prefill, init = result["prefill_ticks"], result["init_ticks"]
    require(prefill == golden["prefill"], f"{group}: prefill time differs")
    require(prefill + init + decode == timing["end_tick"], f"{group}: end-to-end accounting")
    require(all(a["complete"] and a["layer_count"] == LAYERS and a["context_length"] == PROMPT+i
                for i, a in enumerate(result["workload_checks"]))
            and len(result["workload_checks"]) == STEPS, f"{group}: incomplete layer or KV coverage")
    proofs = result["pim_reference_checks"]
    require(proofs == (0 if gpu_only else STEPS*LAYERS), f"{group}: native AS coverage")

    toggles = None
    feedback = result.get("feedback", {})
    remap = read(path/"key-remap-validation.json") if (path/"key-remap-validation.json").is_file() else {}
    if group not in ("gpu-only", "paise"):
        a, b, c = toggles = [int(flag) for flag in group]
        require(manifest["frontend"] == ("atu_forward" if a else "dla"), f"{group}: A switch")
        require(manifest["feedback"]["rule"] == ("algorithm1_subtract" if b else "static"),
                f"{group}: B switch")
        require(manifest["key_layout"] == ("migrate" if c else "fixed"), f"{group}: C switch")
        require((manifest["feedback"]["window"], manifest["feedback"]["smoothing"],
                 manifest["copy_overlap"], manifest["key_copy_policy"]) == (8, 0.8, "gpu-tail", "fill-idle"),
                f"{group}: control parameter drift")
        require(feedback["decisions"] == (STEPS*LAYERS if b else 0), f"{group}: missing B decisions")
        require(remap["verified_layers"] == (LAYERS if c else 0), f"{group}: K validation coverage")
        require((remap["commit_after_step"] is not None) == bool(c), f"{group}: K publication")
        require(remap["background_ticks"] == remap["hidden_ticks"] + remap["exposed_ticks"],
                f"{group}: C overlap accounting")
        require(result["placement"]["plan"] == golden["start_plan"], f"{group}: placement prior differs")
    elif group == "paise":
        require((manifest["frontend"], manifest["variant"], manifest["output_path"]) == ("dla", "auto", "active")
                and "--feedback" not in manifest["argv"] and "feedback" not in result,
                "PAISE: wrong archived static path")
    else:
        require(init == 0 and not result["placement"]["plan"], "GPU-only charged PIM preparation")

    with np.load(path / "numerical.npz") as arrays:
        require(np.array_equal(arrays["prompt"], golden["prompt"]), f"{group}: prompt is different")
        require(arrays["tokens"].shape == (STEPS, BATCH), f"{group}: wrong greedy output shape")
        same = int(np.count_nonzero(arrays["tokens"] == golden["tokens"]))
        logit_equal = bool(np.array_equal(arrays["logits"], golden["logits"]))
    row = {
        "case": group, "name": LABELS[group], "switches": toggles,
        "rerun": group in ("gpu-only", "010", "001"), "route": str(path),
        "decode_ticks": decode, "prefill_ticks": prefill, "init_ticks": init,
        "total_ticks": timing["end_tick"],
        "decode_ms": decode*1000/TICK_HZ, "total_ms": timing["end_tick"]*1000/TICK_HZ,
        "pim_reference_checks": proofs, "tokens_equal_to_000": same, "logits_equal_to_000": logit_equal,
        "online_decisions": feedback.get("decisions", 0), "device_switches": feedback.get("gpu_switch_calls", 0),
        "feedback_updates": feedback.get("updates", 0),
        "remap_commit_after_step": remap.get("commit_after_step"),
        "remap_hidden_ticks": remap.get("hidden_ticks", 0), "wall_seconds": execution["wall_seconds"],
        "manifest_sha256": sha(path/"manifest.json"), "result_sha256": sha(path/"result.json"),
    }
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--project", type=Path, default=Path("/home/lizr/projects/PAISE"))
    cli.add_argument("--partial", action="store_true")
    opts = cli.parse_args()
    root, run = opts.project.resolve(), opts.run.resolve()
    control = root/"results/ablation-reviewer-baseline-20261119"
    previous = read(control/"preflight.json")
    earlier = read(control/"verified-baseline.json")
    cases = {"gpu-only": run/"gpu-only",
             "paise": root/"results/reproduction-active-output-20261117/paise-auto-s768-o16",
             "000": Path(previous["output"])}
    cases.update({tag: Path(previous["existing_matched"][arm]["path"]) for tag, arm in OLD_TAGS.items()})
    cases.update({tag: run/tag for tag in ("010", "001")})
    old_proof = {row["group"]: row for row in earlier["controls"]}
    baseline = read(cases["000"]/"manifest.json")
    zero_result = read(cases["000"]/"result.json")
    require(sha(cases["000"]/"manifest.json") == earlier["baseline_execution"]["receipts"]["manifest.json"],
            "All-off reference manifest changed")
    require(sha(cases["000"]/"result.json") == earlier["baseline_execution"]["receipts"]["result.json"],
            "All-off reference result changed")
    with np.load(cases["000"]/"numerical.npz") as model:
        golden = {key: model[key] for key in ("prompt","tokens","logits")}
    golden.update(prefill=zero_result["prefill_ticks"], start_plan=zero_result["placement"]["plan"])
    tested, pending = [], []
    for tag in LABELS:
        path = cases[tag]
        if tag in ("gpu-only", "010", "001") and not (run/f"{tag}.exit").is_file():
            pending.append(tag)
            continue
        if tag in ("gpu-only", "010", "001"):
            require((run/f"{tag}.exit").read_text().strip() == "0", f"{tag}: driver exit failed")
        row = capture(tag, path, baseline, golden)
        if tag in OLD_TAGS:
            arm = OLD_TAGS[tag]
            require(row["manifest_sha256"] == previous["existing_matched"][arm]["manifest_sha256"]
                    and math.isclose(row["decode_ms"], old_proof[arm]["decode_ms"], abs_tol=1e-12),
                    f"{tag}: old verified inputs or time changed")
        if tag in ("010", "001"):
            new_manifest = read(path/"manifest.json")
            require(new_manifest["files_sha256"] == baseline["files_sha256"],
                    f"{tag}: binary, profile, checkpoint or module differs from 000")
            require(row["tokens_equal_to_000"] == STEPS*BATCH and row["logits_equal_to_000"],
                    f"{tag}: native numerical checking differs")
        tested.append(row)
    require(not pending or opts.partial, f"Incomplete live cases: {pending}")
    require(tested and tested[0]["case"] == "gpu-only", "Wait for the common GPU-only control")
    gpu = tested[0]
    for row in tested:
        for phase in ("decode","total"):
            row[phase+"_speedup"] = gpu[phase+"_ticks"] / row[phase+"_ticks"]
    weights = baseline["workload"]
    info = {"run": str(run), "complete": not pending, "pending": pending, "tick_hz": TICK_HZ,
            "workload": {k: weights[k] for k in ("model","batch","input_length","output_length","kv_capacity","seed")},
            "layers": LAYERS, "python": baseline["python"], "numpy": baseline["numpy"],
            "git_head": baseline["git_head"], "baseline": "gpu-only",
            "weights_sha256": baseline["weights_sha256"], "hardware_sha256": hardware_hash(baseline),
            "checkpoint": baseline["source"], "rows": tested}
    if opts.partial:
        print(json.dumps(info, indent=2))
    else:
        with (run/"verified-matrix.json").open("x", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2)
            stream.write("\n")
        with (run/"common-gpu-only.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tested[0]))
            writer.writeheader()
            writer.writerows(tested)
        print(f"Verified {len(tested)} rows under one GPU-only reference.")


if __name__ == "__main__":
    main()
