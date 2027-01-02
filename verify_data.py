"""Verify the LLM-PTP data release and cross-check the timing and layout tables."""

import argparse
import csv
from contextlib import ExitStack
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

LEGACY_MANIFEST = "b774166def820a76acf7aec8df293dd465420cbf3810d4615ac10adc11de610d"
MANIFEST = "8b4241764f4afcbb8d84e1990c3a3396f572925aec60411bb140a9db4e2d28e8"
PAPER_MANIFEST = "4213062d3be55a69025f6480604117978f509ec1220a5fe2a2f23344adfd95aa"
CORE = "LLM-PTP-data-core.zip"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline="")))


def check_files(reader, core_only):
    with reader("manifest.csv") as stream:
        manifest = stream.read()
    version = hashlib.sha256(manifest).hexdigest()
    require(version in {PAPER_MANIFEST, MANIFEST, LEGACY_MANIFEST}, "Unexpected data/manifest.csv")
    checked = 0
    index = {}
    for row in csv_rows(manifest):
        path = row["path"]
        require(path not in index, f"Duplicate manifest entry: {path}")
        index[path] = row["sha256"]
        if core_only and row.get("archive", CORE) != CORE:
            continue
        h = hashlib.sha256()
        count = 0
        with reader(path) as stream:
            while block := stream.read(1024 * 1024):
                count += len(block)
                h.update(block)
        require(count == int(row["bytes"]) and h.hexdigest() == row["sha256"], path)
        checked += 1
    with reader("input-map.csv") as stream:
        sources = csv_rows(stream.read())
    for row in sources:
        require(index[row["path"]] == row["sha256"], row["original"])
    print(f"SHA-256: {checked} files checked, {len(sources)} historical input mappings")
    return {sha: path for path, sha in index.items()}, version


def close(a, b, name):
    require(math.isclose(a, float(b), rel_tol=1e-9, abs_tol=1e-9), f"{name}: {a} vs {b}")


def check_timings(read):
    endpoints = csv_rows(read("02-scheduler-convergence/results/convergence-504-AS-AV-endpoints.csv"))
    keys = {(r["lambda_value"], r["batch"], r["context"], r["operator"]) for r in endpoints}
    require(len(keys) == len(endpoints) == 504, "Incomplete convergence sweep")
    ledger = json.loads(read("03-mechanism-ablation/results/HBM2-four-way-timing.json"))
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


def check_contention(read):
    """Recompute Figure 3 from unrounded times and the first differing AS call."""
    study = "09-ABC-contention-sweep"
    summary, = (r for r in csv_rows(read(f"{study}/analysis/C-feedback.csv")) if r["peers"] == "12")
    arms = {r["arm"]: r for r in csv_rows(read(f"{study}/analysis/arms.csv")) if r["peers"] == "12"}
    fixed, remapped = arms["110"], arms["111"]
    delta = 1000 * (float(remapped["decode_ms"]) - float(fixed["decode_ms"]))
    wait = 1000 * (float(remapped["extra_link_ms"]) - float(fixed["extra_link_ms"]))
    close(wait, summary["extra_link_wait_us"], "Link waiting (us)")
    close(wait - delta, summary["non_congestion_time_saved_us"], "Other savings (us)")
    close(-delta, summary["net_decode_saved_us"], "Net saving (us)")

    traces = [csv_rows(read(f"{study}/results/p12-ABC{arm}/feedback.csv")) for arm in ("110", "111")]
    require(all(len(t) == 32 * 12 for t in traces), "Incomplete 12-stream feedback")
    changes = []
    for a, b in zip(*traces, strict=True):
        require((a["token"], a["layer"]) == (b["token"], b["layer"]), "Mismatched calls")
        if a["resource"] != b["resource"]:
            changes.append((a, b))
    require(len(changes) == 10, "Unexpected number of device changes")
    for arm, call in zip(("110", "111"), changes[0], strict=True):
        close(float(arms[arm]["eta"]), summary["eta_cutoff"], "Switching threshold")
        close(float(call["eta_before"]), summary[f"{arm}_eta_before"], "Feedback coefficient")
        require(call["resource"] == summary[f"{arm}_resource"], "Device mismatch")
        require(int(call["token"]) + 1 == int(summary["first_difference_step"]), "Step mismatch")
        require(int(call["layer"]) + 1 == int(summary["first_difference_layer"]), "Layer mismatch")
    print(f"Figure 3: {len(changes)} device changes, {wait:+.2f} {delta-wait:+.2f} = {delta:+.2f} us")


def check_layout(read, paper):
    base = "10-k-write-distribution"
    updates = 0
    if paper:
        run = "gpt2_small-b8-k1024-p512-1024-s88731"
        steps = csv_rows(read(f"{base}/results/{run}/steps.csv"))
        require(len(steps) == 512, "Incomplete Figure 2(b) append sequence")
        for pos, row in enumerate(steps, 512):
            require(int(row["pos"]) == pos and int(row["kv_len"]) == pos + 1, run)
            require((row["writes"], row["channels"], row["peak_ch"]) == ("384", "4", "96"), run)
        updates = len(steps)
        cases = []
    else:
        cases = csv_rows(read(f"{base}/analysis/cases.csv"))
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
    tags = ("L1536", "Lrepeat") if paper else ("G1024", "L1024", "L1536", "Lrepeat")
    for tag in tags:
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


def verify(reader, core_only=False):
    paths, version = check_files(reader, core_only)
    # The earlier data archive used different names for two tables.
    previous = {
        "02-scheduler-convergence/results/convergence-504-AS-AV-endpoints.csv":
            "bd69ac6052cad916eecf28242b6b1c97c7fa075174053de11caed3244fa6dc4f",
        "03-mechanism-ablation/results/HBM2-four-way-timing.json":
            "9714dedd8e350dd0511f3f3ffeef83dce0b6b6687a415d49e6881105da9a52b5",
    }

    def read(path):
        name = paths.get(previous.get(path), "experiments/" + path)
        with reader(name) as stream:
            return stream.read()

    check_timings(read)
    if version != LEGACY_MANIFEST:
        check_contention(read)
    check_layout(read, version == PAPER_MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Verify the ZIP without extracting it")
    source.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--core", action="store_true", help="Check only the files in the core package")
    args = parser.parse_args()
    if args.archive:
        with ExitStack() as stack:
            archives = [args.archive]
            if args.archive.name == CORE and not args.core:
                archives.extend(sorted(args.archive.parent.glob("arrays-*.zip")))
            members = {}
            for source_path in archives:
                archive = stack.enter_context(ZipFile(source_path))
                for name in archive.namelist():
                    require(name not in members, f"Duplicate ZIP member: {name}")
                    members[name] = archive

            def open_member(name):
                key = "data/" + name
                if key not in members:
                    raise FileNotFoundError(f"Missing {key}. Check the array packages or use --core.")
                return members[key].open(key)

            verify(open_member, args.core)
    else:
        verify(lambda name: (args.data / name).open("rb"), args.core)


if __name__ == "__main__":
    main()
