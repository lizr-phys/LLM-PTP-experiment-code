"""Verify the LLM-PTP data release and cross-check the timing and layout tables."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

MANIFEST = "b774166def820a76acf7aec8df293dd465420cbf3810d4615ac10adc11de610d"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline="")))


def check_files(reader):
    with reader("manifest.csv") as stream:
        manifest = stream.read()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Unexpected data/manifest.csv")
    index = {}
    for row in csv_rows(manifest):
        path = row["path"]
        require(path not in index, f"Duplicate manifest entry: {path}")
        h = hashlib.sha256()
        count = 0
        with reader(path) as stream:
            while block := stream.read(1024 * 1024):
                count += len(block)
                h.update(block)
        require(count == int(row["bytes"]) and h.hexdigest() == row["sha256"], path)
        index[path] = row["sha256"]
    with reader("input-map.csv") as stream:
        sources = csv_rows(stream.read())
    for row in sources:
        require(index[row["path"]] == row["sha256"], row["original"])
    print(f"SHA-256: {len(index)} files, {len(sources)} historical inputs")


def close(a, b, name):
    require(math.isclose(a, float(b), rel_tol=1e-9, abs_tol=1e-9), f"{name}: {a} vs {b}")


def check_timings(read):
    endpoints = csv_rows(read("02-scheduler-convergence/results/稳定次数-504个AS与AV端点.csv"))
    keys = {(r["lambda_value"], r["batch"], r["context"], r["operator"]) for r in endpoints}
    require(len(keys) == len(endpoints) == 504, "Incomplete convergence sweep")
    ledger = json.loads(read("03-mechanism-ablation/results/四方案-HBM2同平台计时.json"))
    require({r["key"] for r in ledger["rows"]} == {"gpu-only", "paise", "attacc", "111"},
            "Incomplete HBM2 comparison")
    for row in ledger["rows"]:
        require(sum(row["steps"]) == row["decode_ticks"], row["key"])
        require(row["prep_ticks"] + row["prefill_ticks"] + row["decode_ticks"] == row["total_ticks"],
                row["key"])
    print(f"Convergence: {len(keys)} endpoints. HBM2: {len(ledger['rows'])} timing ledgers")

    scoring = csv_rows(read("05-journal-validation/analysis/B-paired.csv"))
    sweep = csv_rows(read("09-ABC-contention-sweep/analysis/B-comparison.csv"))
    for row in scoring:
        pct = 100 * (1 - float(row["online_ms"]) / float(row["fixed_ms"]))
        close(pct, row["decode_saving_pct"], f"05 {row['arm']} {row['peers']} peers")
    for row in sweep:
        for segment in ("decode", "request", "joint_finish"):
            off, on = (float(row[f"{segment}_{mode}_ms"]) for mode in ("off", "on"))
            close(100 * (off - on) / off, row[f"{segment}_reduction_pct"], segment)
            close(1000 * (off - on), row[f"{segment}_saved_us"], segment)
    print(f"Paired comparisons: {len(scoring)} scoring rows, {len(sweep)} contention rows")


def check_layout(read):
    base = "10-k-write-distribution"
    cases = csv_rows(read(f"{base}/analysis/cases.csv"))
    updates = 0
    for case in cases:
        end = int(case["last"]) + 1
        run = "{model}-b{batch}-k{capacity}-p{first}-{end}-s{seed}".format(end=end, **case)
        steps = csv_rows(read(f"{base}/results/{run}/steps.csv"))
        require(len(steps) == int(case["steps"]), run)
        for pos, row in enumerate(steps, int(case["first"])):
            require(pos == int(row["pos"]) and int(row["kv_len"]) == pos + 1, run)
            require(row["writes"] == case["writes"] and row["channels"] == case["active_ch"], run)
            close(64 * int(row["peak_ch"]) / int(row["writes"]), row["ch_peak_mean"], run)
        close(sum(int(r["cycles"]) for r in steps) / len(steps), case["mean_cycles"], run)
        updates += len(steps)

    samples = 0
    for tag in ("G1024", "L1024", "L1536", "Lrepeat"):
        prefix = f"11-k-layout-growth/analysis/{tag}"
        channels = csv_rows(read(prefix + "-channels.csv"))
        curve = csv_rows(read(prefix + "-curve.csv"))
        for row, point in zip(channels, curve, strict=True):
            counts = [int(row[f"ch{i}"]) for i in range(64)]
            require(row["length"] == point["length"] and sum(counts) == int(point["words"]), tag)
            mean = sum(counts) / 64
            cv = math.sqrt(sum((x - mean) ** 2 for x in counts) / 64) / mean
            close(cv, point["channel_cv"], f"{tag} length {point['length']}")
            samples += 1
    print(f"Layout: {updates} K-write steps, {samples} channel distributions")


def verify(reader):
    check_files(reader)

    def read(path):
        with reader("experiments/" + path) as stream:
            return stream.read()

    check_timings(read)
    check_layout(read)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Verify the ZIP without extracting it")
    source.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), "Duplicate ZIP member")
            verify(lambda name: archive.open("data/" + name))
    else:
        verify(lambda name: (args.data / name).open("rb"))


if __name__ == "__main__":
    main()
