#!/usr/bin/env python3
"""Run one reviewer-requested arm through the complete decoded model."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "tests", "scripts")]

from dla_profile_cache import install
from paise.ablation_pilot import ResourceClock
from paise.ablation_reviewer import ReviewerExecutor
from paise.hardware import Hardware
from paise.model import KVCache, SPECS, Transformer, check_decode_workload
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from prepare_reviewer_ablation_profiles import HARDWARE, WEIGHTS, read, sha
from replay_pim_fp16 import PIMArithmeticReference


def save_decisions(path, decisions):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)


def same_route(path, decisions):
    with path.open() as handle:
        old = list(csv.DictReader(handle))
    fields = ("token", "layer", "operator", "context", "resource")
    for left, right in zip(old, decisions, strict=True):
        if any(left[field] != str(right[field]) for field in fields):
            raise ValueError("Same-placement comparator took a different route")


def prefix_state(model, cache, stats, executor, prompt, plan):
    """Reuse a fully computed prefix under the same weights, input and math."""
    identity = dict(
        model=model.spec.as_dict(), batch=int(prompt.shape[0]),
        prompt_sha256=hashlib.sha256(prompt.tobytes()).hexdigest(),
        weights_sha256=WEIGHTS, hardware_sha256=sha(HARDWARE),
        numpy_version=np.__version__, phase="prefill", blas_threads="1",
        sources={name: plan["frozen_sources"][name] for name in (
            "src/paise/model.py", "src/paise/pretrained.py", "src/paise/experiment.py",
            "src/paise/ablation_reviewer.py", "src/paise/hardware.py"
        )},
    )
    directory = Path(plan["prefix_directory"])
    directory.mkdir(exist_ok=True)
    batch = int(prompt.shape[0])
    receipt = directory / f"b{batch}.json"
    values = directory / f"b{batch}.npz"
    with (directory / f"b{batch}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.is_file():
            old = read(receipt)
            if old["identity"] != identity or old["sha256"] != sha(values):
                raise ValueError("Stored prefix has a different workload or contents")
            with np.load(values, allow_pickle=False) as prefix:
                length = int(prefix["length"])
                if length != prompt.shape[1] - 1:
                    raise ValueError("Incorrect prefix length")
                for key in ("k", "v"):
                    target = getattr(cache, key)[..., :length, :]
                    data = prefix[key]
                    if data.shape != target.shape or data.dtype != target.dtype:
                        raise ValueError("Malformed prefix cache")
                    target[...] = data
            cache.length = length
            for event in old["events"]:
                if event["phase"] != "prefill" or event["start_tick"] != stats.backend.now():
                    raise ValueError("Incorrect stored prefix event order")
                stats.backend.elapse(event["duration_ticks"])
                stats.events.append(dict(event))
            if stats.backend.now() != old["ticks"]:
                raise ValueError("Stored prefix accounting does not close")
            return dict(reused=True, receipt=str(receipt), sha256=old["sha256"])
        if values.exists():
            raise ValueError("Prefix archive exists without its completed receipt")
        executor.set_phase("prefill")
        model.forward(prompt[:, :-1], cache)
        np.savez(values, length=cache.length, k=cache.k[..., :cache.length, :],
                 v=cache.v[..., :cache.length, :])
        old = dict(identity=identity, sha256=sha(values), ticks=stats.backend.now(),
                   events=list(stats.events))
        with receipt.open("x", encoding="utf-8") as handle:
            json.dump(old, handle, indent=2)
            handle.write("\n")
        return dict(reused=False, receipt=str(receipt), sha256=old["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    arm = next(row for row in plan["arms"] if row["id"] == args.arm)
    out = args.output.resolve()
    if out.parent.parent != args.plan.resolve().parent or out.parent.name != "cases":
        raise ValueError("Case directory must belong to the declared study")
    out.mkdir(parents=True, exist_ok=False)
    for name, expected in plan["frozen_sources"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    sources = read(plan["profiles"])
    if sha(plan["profiles"]) != plan["profiles_sha256"] or sha(HARDWARE) != sources["hardware_sha256"]:
        raise ValueError("Frozen service profile or hardware changed")
    profile = sources["profiles"][str(arm["batch"])]
    for section in ("training", "evaluation"):
        for name, expected in profile[section]["sources"].items():
            if sha(name) != expected:
                raise ValueError(f"Historical evidence changed: {name}")

    install(ROOT, Path(plan["cache_directory"]), out / "dla-cache-audit.json")
    plan["B_assumptions"]["initial_prediction_bias"] = arm["bias"]
    batch = arm["batch"]
    spec = SPECS["gpt2_small"]
    hardware = Hardware(HARDWARE)
    clock = ResourceClock(hardware)
    stats = Statistics(clock)
    executor = ReviewerExecutor(spec, hardware, stats, plan, arm, batch, profile,
                                PIMArithmeticReference)
    weights = GPT2Weights(ROOT / plan["weights_dir"])
    if weights.sha256 != WEIGHTS:
        raise ValueError("The checkpoint differs from the baseline")
    model = Transformer(spec, plan["seed"], executor, weights=weights)
    prompt = np.random.default_rng(plan["seed"]).integers(
        0, spec.vocab, (batch, plan["input_length"]), dtype=np.int64
    )
    cache = KVCache(spec, batch, plan["pim_kv_capacity"])
    start = time.monotonic()
    prefix = prefix_state(model, cache, stats, executor, prompt, plan)
    prefill = clock.now()
    executor.initialize_pilot(cache)
    initialization = clock.now() - prefill
    stats.start = clock.now()
    tokens = []
    logits = []
    hidden = []
    token = prompt[:, -1:]
    for step in range(plan["output_length"]):
        executor.set_phase("decode", step)
        prediction = model.forward(token, cache)[:, -1, :]
        token = np.argmax(prediction, axis=-1).astype(np.int64)[:, None]
        tokens.append(token[:, 0].copy())
        logits.append(prediction.copy())
        hidden.append(model.last_hidden[:, 0].copy())
        executor.after_token(step)
        print("DECODE", arm["id"], step + 1, plan["output_length"],
              clock.now() - stats.start, flush=True)
    stats.end = clock.now()

    check_decode_workload(executor.calls, spec, plan["output_length"], plan["input_length"], batch)
    if len(executor.decisions) != spec.layers * 2 * plan["output_length"]:
        raise ValueError("Incorrect attention call count")
    if executor.checks["kv_masked_and_logical"] != spec.layers * 2 * plan["output_length"]:
        raise ValueError("Incomplete mirror validation")
    if arm.get("match_placement"):
        same_route(out.parent / arm["match_placement"] / "decisions.csv", executor.decisions)
    if arm["C"]:
        fixture = executor.fixture
        if fixture.fabric.completed_migrations != 1 or not executor.migration_work["mirror_write_bytes"]:
            raise ValueError("Copy, update and switch are required for the remapping contrast")
        if executor.migration_work["migration_read_bytes"] != fixture.grain_bytes:
            raise ValueError("Migration did not read a complete grain")
        if executor.migration_work["migration_write_bytes"] != fixture.grain_bytes:
            raise ValueError("Migration did not write a complete grain")
    if any(not np.isfinite(x).all() for x in logits + hidden):
        raise ValueError("Non-finite model output")
    timing = stats.finish(out)
    save_decisions(out / "decisions.csv", executor.decisions)
    np.savez(out / "numerical.npz", prompt=prompt, tokens=np.stack(tokens),
             logits=np.stack(logits), hidden=np.stack(hidden),
             key=cache.k[..., :cache.length, :], value=cache.v[..., :cache.length, :])
    report = dict(
        status="passed", arm=arm, model=spec.as_dict(), weights_sha256=weights.sha256,
        seed=plan["seed"], batch=batch, input_length=plan["input_length"],
        output_length=plan["output_length"], pim_kv_capacity=plan["pim_kv_capacity"],
        hardware_sha256=sha(HARDWARE), profiles_sha256=plan["profiles_sha256"],
        frozen_plan_sha256=sha(args.plan), precision=plan["precision"],
        timing=timing, prefill_ticks=prefill, initialization_ticks=initialization,
        prefix=prefix,
        decisions=dict(Counter(row["resource"] for row in executor.decisions)),
        checks=dict(executor.checks), placement_matched_to=arm.get("match_placement"),
        routed_PIM_reads_by_generation=dict(executor.mapped_pim_activity),
        atu_initial_work=executor.atu_work_before_decode,
        atu_runtime_work=dict(executor.atu.work - Counter(executor.atu_work_before_decode)),
        capacity=executor.footprint,
        migration_work=dict(executor.migration_work), migration_ticks=dict(executor.migration_ticks),
        migration_records=executor.migration_records, fixture=executor.fixture.summary(),
        decode_scope="Full model, complete generated-token graph",
        service_scope="Matched native service profiles replayed on a serial resource clock",
        C_scope="Authorized one-grain migration fixture with unchanged bank placement",
        B_scope=plan["B_assumptions"]["rule"],
        wall_seconds=time.monotonic() - start,
        numerical_sha256=sha(out / "numerical.npz"),
    )
    with (out / "result.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("REVIEWER_ARM_PASSED", arm["id"], timing["simulated_ticks"], flush=True)


if __name__ == "__main__":
    main()
