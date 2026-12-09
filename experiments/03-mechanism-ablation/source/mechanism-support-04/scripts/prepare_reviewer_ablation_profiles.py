#!/usr/bin/env python3
"""Prepare matched PIM service data from qualified, immutable source traces."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUMMARY = ROOT / "results/m1-grid-20261022-v2/analysis/summary.csv"
REFERENCES = ROOT / "results/r2c2-closedloop-v4-20261030/references.json"
HARDWARE = ROOT / "configs/hardware/gpu_trace_512.json"
WEIGHTS = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
OPS = ("attention_scores", "attention_values")
PIM_PHASES = ("kernel", "readback", "wait")
KV_PHASES = ("rmw_read", "write", "wait")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def summarize(events):
    durations = [int(row["duration_ticks"]) for row in events]
    if any(value < 0 for value in durations):
        raise ValueError("Negative measured duration")
    result = dict(samples=len(events),
                  nominal_ticks=round(median(durations)) if durations else 0,
                  minimum_ticks=min(durations, default=0),
                  maximum_ticks=max(durations, default=0))
    for key in ("read_bytes", "write_bytes", "input_upload_bytes"):
        result[key] = sorted({int(row[key]) for row in events if row.get(key)})
    return result


def get_components(events, short_names=False):
    by_index = defaultdict(list)
    range_by_name = defaultdict(list)
    for event in events:
        by_index[(event["token"], event["layer"])].append(event)
    if not by_index:
        raise ValueError("Empty observations")
    for row in by_index.values():
        by_name = {event["name"]: event for event in row}
        if len(row) != len(by_name):
            raise ValueError("Duplicate event in operator block")
        for name, prefix in zip(OPS, ("as", "av"), strict=True):
            actual_prefix = prefix if short_names else name
            for phase in PIM_PHASES:
                original = actual_prefix + "." + phase
                if phase != "wait" and original not in by_name:
                    raise ValueError(f"Incomplete PIM service {original}")
                value = by_name.get(original, dict(duration_ticks=0))
                range_by_name[prefix + "." + phase].append(value)
        for kind in ("k", "v"):
            for phase in KV_PHASES:
                key = f"kv.{kind}.{phase}"
                if phase == "write" and key not in by_name:
                    raise ValueError(f"Incomplete resident update {key}")
                range_by_name[key].append(by_name.get(key, dict(duration_ticks=0)))
    return {name: summarize(rows) for name, rows in range_by_name.items()}


def m1_profile(row):
    directory = Path(row["source_run"])
    result = read(directory / "result.json")
    config = read(directory / "config.json")
    if (sha(directory / "result.json") != row["result_sha256"] or
            sha(directory / "operators.csv") != row["operators_sha256"]):
        raise ValueError(f"M1 source drift {directory}")
    if (result["mode"] != "paise" or result["offload_policy"] != "as_av" or
            result["weights_sha256"] != WEIGHTS or result["pim_kv_capacity"] != 1024 or
            result["seed"] != 7 or config["hardware_sha256"] != sha(HARDWARE) or
            read(directory / "execution.json")["exit_code"] != 0):
        raise ValueError(f"Unqualified M1 source {directory}")
    receipt = directory / "execution.json"
    with (directory / "operators.csv").open() as handle:
        events = list(csv.DictReader(handle))
    decode = [event for event in events if event["phase"] == "decode"]
    if sum(int(event["duration_ticks"]) for event in decode) != result["timing"]["simulated_ticks"]:
        raise ValueError("Source decode intervals do not close")
    attention_blocks = {(e["token"], e["layer"]) for e in decode if e["name"] == "as.kernel"}
    if len(attention_blocks) != 12 * result["output_length"]:
        raise ValueError("M1 source does not cover all layer/step pairs")
    groups = defaultdict(list)
    for event in events:
        if event["phase"] == "initialization":
            groups[event["name"]].append(event)
    return dict(
        components=get_components([e for e in decode if (e["token"], e["layer"]) in attention_blocks],
                                  short_names=True),
        initialization={name: summarize(group) for name, group in groups.items()},
        batch=result["batch"], context=result["input_length"],
        steps=result["output_length"],
        sources={str(directory / filename): sha(directory / filename) for filename in
                 ("result.json", "operators.csv", "config.json", receipt.name)},
        qualification=row["qualification"],
    )


def training_profile(path, batch, context):
    result = read(path)
    base = path.parent
    execution = read(base / "execution.json")
    if (result["status"] != "passed" or result["mode"] != "calibration" or
            result["seed"] != 7 or result["batch"] != batch or
            result["context"] != context or result["capacity"] != 1024 or
            result["hardware_sha256"] != sha(HARDWARE) or execution["exit_code"] != 0 or
            not all(value <= result["calibration_precision_gate"]
                    for value in result["quarter_relative_spread"].values())):
        raise ValueError(f"Unqualified independent calibration {path}")
    events = [json.loads(line) for line in (base / "events.jsonl").open()]
    if sum(event["duration_ticks"] for event in events) != result["formal_ticks"]:
        raise ValueError("Training trace timing does not close")
    if len({(row["token"], row["layer"]) for row in events}) != result["samples"]:
        raise ValueError("Training sample count differs")
    return dict(components=get_components(events),
                sources={str(base / x): sha(base / x) for x in
                         ("result.json", "execution.json", "events.jsonl", "observations.csv")},
                batch=batch, context=context, steps=result["samples"],
                qualification="independent captured one-layer native PIM reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with SOURCE_SUMMARY.open(encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    refs = read(REFERENCES)
    profiles = {}
    for batch in (1, 4, 8):
        rows = {int(row["input_length"]): row for row in source_rows
                if int(row["batch"]) == batch and row["mode"] == "paise"
                and row["condition"] in ("A", "S")}
        evaluation = m1_profile(rows[512])
        training = (m1_profile(rows[128]) if batch == 1 else
                    training_profile(Path(refs[f"b{batch}-c512-p1024"]), batch, 512))
        for key, item in training["components"].items():
            measured = evaluation["components"][key]
            for field in ("read_bytes", "write_bytes", "input_upload_bytes"):
                if item[field] != measured[field]:
                    raise ValueError(f"Geometry mismatch in {key}: {field}")
        profiles[str(batch)] = dict(training=training, evaluation=evaluation)
    report = dict(
        scope="Independent native timing profiles, used in a serial device resource model",
        exact_geometry="GPT2 AS/AV, Scheme9 64 channels, 1024 reserved KV positions",
        nominal="Median individual phase. Phase extrema are a conservative service sensitivity.",
        training="Completed source from a different run and attention schedule",
        evaluation="48 completed full-model PIM calls per AS/AV per batch at contexts 512..515",
        limits="Stationary service over a short decode interval. Phase times do not simulate new DRAM history.",
        hardware_sha256=sha(HARDWARE), weighting="Every measured phase occurrence equally weighted",
        m1_summary_sha256=sha(SOURCE_SUMMARY), profiles=profiles,
    )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("Qualified separate training and evaluation timing for batches", list(profiles), flush=True)


if __name__ == "__main__":
    main()
