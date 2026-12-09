#!/usr/bin/env python3
"""Compare two legal copy chunk sizes on a recorded full decode trajectory."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paise.ablation_reviewer import MappedValues
from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout
from paise.ptp_fixture import FixtureCostModel
from prepare_reviewer_ablation_profiles import HARDWARE, read, sha


def replay(trajectory, prefix, result, parameters, hardware, chunk_words):
    # Same physical word and table semantics as the complete model worker.
    batch = result["batch"]
    capacity = result["pim_kv_capacity"]
    heads, width = 12, 64
    with np.load(prefix, allow_pickle=False) as initial, \
            np.load(trajectory, allow_pickle=False) as final:
        length = int(initial["length"])
        before = np.zeros((batch * heads, width, capacity), np.float16)
        before[:, :, :length] = initial["v"][0].reshape(
            batch*heads, length, width
        ).transpose(0, 2, 1)
        updates = final["value"][0, :, :, length:].copy()
    layout = ColumnSequentialLayout(batch*heads, width, capacity,
                                    hardware.pim["channels"], 1)
    layout.pack(before)
    fixture = MappedValues(layout, parameters["management_granularity_bytes"],
                           result["input_length"])
    meter = FixtureCostModel(hardware, parameters)
    work = Counter()
    costs = Counter()
    output = []
    for step in range(result["output_length"]):
        mark = len(fixture.ledger.events)
        position = length+step
        sample = updates[:, :, step].reshape(batch*heads, width)
        layout.v_update(position, sample)
        fixture.update(position, sample)
        part, count = meter.incremental(fixture.ledger.events[mark:])
        costs.update(part)
        work.update(count)
        phase_ticks = sum(part.values())
        fixture.verify(layout.image, step, "foreground")
        mark = len(fixture.ledger.events)
        poll = hardware.cost(8, 0, 4, 1, descriptor=False).upper_ticks
        costs["remap_sync"] += poll
        phase_ticks += poll
        if step == parameters["trigger_after_token"]:
            fixture.prepare()
        if fixture.fabric.shadow is not None:
            fixture.fabric.copy_step(chunk_words)
            fixture.verify(layout.image, step, "copy")
            if fixture.fabric.state == "ready":
                fixture.fabric.activate()
        part, count = meter.incremental(fixture.ledger.events[mark:])
        costs.update(part)
        work.update(count)
        phase_ticks += sum(part.values())
        packed, _ = fixture.packed_image()
        if packed.tobytes() != layout.image.tobytes():
            raise ValueError("Migrated packed input differs")
        output.append(dict(token=step, total_added_ticks=phase_ticks,
                           visible_generation=fixture.fabric.active.generation))
    if fixture.fabric.completed_migrations != 1 or work["mirror_write_bytes"] <= 0:
        raise ValueError("The comparison must exercise copy, mirroring and switch")
    if work["migration_read_bytes"] != fixture.grain_bytes or work["migration_write_bytes"] != fixture.grain_bytes:
        raise ValueError("Incomplete copied image")
    return dict(work=dict(work), costs=dict(costs), steps=output, chunk_words=chunk_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = args.study
    hardware = Hardware(HARDWARE)
    rows = []
    inputs = {}
    for stage, key in (("main-01", "b1-atu-remap"), ("main-01", "b4-atu-remap"),
                       ("stress-01", "b8-atu-remap"), ("stress-01", "b8-full"),
                       ("feedback-improvement-01", "b8-full-first-window")):
        base = study/stage
        case = base/"cases"/key
        result_path = case/"result.json"
        trace = case/"numerical.npz"
        result = read(result_path)
        if sha(trace) != result["numerical_sha256"]:
            raise ValueError("Case numerical evidence changed")
        if read(base/(key+"-execution.json"))["exit_code"] != 0:
            raise ValueError("Source case failed")
        prefix = study/"prefixes"/f'b{result["batch"]}.npz'
        if sha(prefix) != result["prefix"]["sha256"]:
            raise ValueError("Parent prefix changed")
        plan_path = base/"plan.json"
        parameters = read(plan_path)["C_fixture"]
        original = replay(trace, prefix, result, parameters, hardware,
                          parameters["copy_chunk_words"])
        if original["work"] != result["migration_work"] or original["costs"] != result["migration_ticks"]:
            raise ValueError(f"Original migration replay lost work at {key}")
        longer = replay(trace, prefix, result, parameters, hardware, 256)
        choices = []
        with (case/"decisions.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row["layer"] == "0" and row["operator"] == "attention_values":
                    choices.append(row["resource"])
        scenarios = []
        for candidate in (original, longer):
            end = next(row["token"] for row in candidate["steps"] if row["visible_generation"] == 1)
            use = choices[end+1:].count("pim")
            cost = sum(candidate["costs"].values())/hardware.tick_hz*1e6
            peak = max(row["total_added_ticks"] for row in candidate["steps"])/hardware.tick_hz*1e6
            scenarios.append(dict(
                chunk_words=candidate["chunk_words"], switch_step=end+1,
                post_switch_pim_uses=use, cost_us=cost, peak_added_step_us=peak,
                break_even_per_use_us=cost/use if use else None,
                work=candidate["work"], component_ticks=candidate["costs"],
            ))
        rows.append(dict(arm=key, condition=stage, batch=result["batch"], scenarios=scenarios,
                         same_data_and_word_service=True, foreground_mirroring_verified=True))
        inputs.update({str(path):sha(path) for path in
                       (result_path,trace,prefix,plan_path,case/"decisions.csv")})
        print(key, [(round(x["cost_us"],5), x["switch_step"],
                     x["post_switch_pim_uses"]) for x in scenarios], flush=True)
    report = dict(status="passed", pairs=rows, artifact_sha256=inputs,
                  scope="Functional remap replay of existing decode values with the serial cost model. "
                        "Same target, 32B word traffic and placement. Larger chunks affect only the "
                        "migration/foreground chronology. No natural bank service gain assumed.")
    with args.output.open("x") as handle:
        json.dump(report,handle,indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
