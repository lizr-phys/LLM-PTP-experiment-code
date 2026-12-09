"""Validate the same-HBM2 comparison from the original functional runs."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from math import isclose
import runpy

import numpy as np

RUN = Path(__file__).resolve().parent
RUNTIME = RUN.parents[1]
PROJECT = RUN.parents[5]
CONTROL = RUN.parent / "controlled-platform-20261126.Sn2p8A"
OLDER = PROJECT / "results/system-horizontal-20261125.ZPPRR1"
STANDARD_BIN = PROJECT / "build/active-remap/libpaise_study.so"
FAST_BIN = PROJECT / "results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so"
ARM = "attacc-placement"
ROWS = (("gpu-only", "gpu-only", "GPU-only"), ("paise", "paise", "PAISE"),
        ("attacc", ARM, "AttAcc placement"), ("111", "llm-ptp", "LLM-PTP"))
TICK_HZ = 1_200_000_000_000
LAYERS, BATCH, INPUT, STEPS = 12, 8, 768, 16
HARDWARE = "configs/hardware/gpu_trace_iccd_1000.json"
COMMON_FIELDS = ("workload", "source", "weights_sha256", "git_head", "python", "numpy")
OUTPUTS = ("operators.csv", "tokens.csv", "components.csv", "manifest.json",
           "result.json", "placement.json", "numerical.npz", "execution.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(test, detail):
    if not test:
        raise ValueError(detail)


def test_port(operators, placement):
    plan = placement["plan"]
    require(set(map(int, plan)) == set(range(LAYERS)), "Incomplete placement plan")
    for layer in plan.values():
        require(layer == dict(qkv="gpu", projection="gpu", ffn_up="gpu", ffn_down="gpu",
                              attention_scores="pim", attention_values="pim"),
                "The fixed attention policy was not installed")
    init = {(int(r["layer"]), r["name"]) for r in operators if r["phase"] == "initialization"}
    for layer in range(LAYERS):
        for tensor in ("attention_scores", "attention_values"):
            for suffix in ("initial_dla", "initial_store.load"):
                require((layer, f"{tensor}.{suffix}") in init, "Initial K/V packing or loading was omitted")
    endpoints = {(step, layer) for step in range(STEPS) for layer in range(LAYERS)}
    decode = [r for r in operators if r["phase"] == "decode"]
    operations = ("as.kernel", "softmax", "av.kernel", "as.link_return", "av.link_return")
    stats = {}
    for name in operations:
        matches = [r for r in decode if r["name"] == name]
        require(len(matches) == len(endpoints)
                and {(int(r["token"]), int(r["layer"])) for r in matches} == endpoints,
                f"Wrong coverage for {name}")
        category = "gpu_compute" if name == "softmax" else "pim_compute" if name.endswith(".kernel") else "transfer"
        require(all(r["category"] == category and int(r["duration_ticks"]) > 0 for r in matches),
                f"Wrong resource or zero execution for {name}")
        stats[name] = len(matches)
    for kind in ("k", "v"):
        written = {(int(r["token"]), int(r["layer"])) for r in decode
                   if r["name"].startswith(f"kv.{kind}.") and r["category"] == "transfer"
                   and int(r["duration_ticks"]) > 0}
        require(written == endpoints, f"Missing native {kind.upper()} updates")
    chains = {}
    times = Counter()
    for row in decode:
        name = row["name"]
        times[row["category"]] += int(row["duration_ticks"])
        if name in operations:
            endpoint = int(row["token"]), int(row["layer"])
            segment = chains.setdefault(endpoint, {})
            segment[name] = int(row["start_tick"]), int(row["end_tick"])
    for chain in chains.values():
        order = ("as.kernel", "as.link_return", "softmax", "av.kernel", "av.link_return")
        require(all(chain[a][1] <= chain[b][0] for a, b in zip(order, order[1:])),
                "AS, GPU softmax, and AV dependencies did not close")
    return stats, dict(times)


def match_log_prefix(arm):
    logs = [(RUN / f"{tag}.log").read_text().splitlines() for tag in (ARM, arm)]
    inits = [[s for s in lines if s.startswith("PREFILL ")] for lines in logs]
    tokens = [[s for s in lines if s.startswith("TOKEN ")] for lines in logs]
    count = min(map(len, tokens))
    require(inits[0] and inits[0] == inits[1] and count >= 2
            and tokens[0][:count] == tokens[1][:count], "Host-optimization cross-check failed")
    return dict(init_ticks_match=True, matched_decode_steps=count, matched_log_lines=tokens[0][:count])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(ARM, ARM + "-fast"), default=ARM)
    args = parser.parse_args()

    history_file = OLDER / "run/verified-horizontal.json"
    old = read(history_file)
    verify_steps = runpy.run_path(OLDER / "run-horizontal.py")["verify_steps"]
    historical = {r["key"]: r for r in old["rows"]}
    gpu_manifest = read(CONTROL / "gpu-only/manifest.json")
    shared = {field: gpu_manifest[field] for field in COMMON_FIELDS}
    expected_fixture = gpu_manifest["files_sha256"]
    for path, expected in expected_fixture.items():
        require(digest(path) == expected, f"Shared input changed: {path}")
    spec = read(RUNTIME / HARDWARE)
    pim = spec["pim"]
    device_path = RUNTIME / pim["device_ini"]
    init_table = dict(row.split("=", 1) for row in device_path.read_text().splitlines() if "=" in row)
    require(spec["tick_hz"] == TICK_HZ and isclose(float(init_table["tCK"]), 1 / 1.2, abs_tol=1e-12)
            and (pim["channels"], pim["banks_per_channel"], pim["memory_mib"], pim["cycle_ticks"])
                == (64, 16, 32768, 1000)
            and spec["gpu"]["memory_bandwidth_GBs"] == 1000
            and spec["gpu"]["gpu_pim_bandwidth_GBs"] == 512, "Wrong hardware")

    rows, generations, prompt_hash = [], {}, None
    raw_digests = {}
    optimization = match_log_prefix(args.arm) if args.arm != ARM else None
    for key, tag, name in ROWS:
        working = RUN if tag == ARM else CONTROL
        arm = args.arm if tag == ARM else tag
        folder = working / arm
        require(int((working / f"{arm}.exit").read_text()) == 0, f"Failed experiment: {arm}")
        require(read(folder / "execution.json")["exit_code"] == 0, f"In-run failure: {arm}")
        manifest = read(folder / "manifest.json")
        require({field: manifest[field] for field in COMMON_FIELDS} == shared, f"{arm}: workload or environment drift")
        fixed = manifest["files_sha256"]
        require(all(fixed.get(path) == val for path, val in expected_fixture.items()), f"{arm}: common input drift")
        if key != "gpu-only":
            build = FAST_BIN if arm == ARM + "-fast" else STANDARD_BIN
            require(fixed.get(str(build)) == digest(build), f"{arm}: wrong native simulator")
            require(all(fixed.get(str(RUNTIME / ini)) == digest(RUNTIME / ini)
                        for ini in (pim["device_ini"], pim["system_ini"])), f"{arm}: wrong HBM2 INI")
        result = read(folder / "result.json")
        steps = verify_steps(folder)
        timing = result["timing"]
        prefill, setup = result["prefill_ticks"], result["init_ticks"]
        end = timing["end_tick"]
        require(prefill == historical["gpu-only"]["prefill_ticks"] and
                prefill + setup == timing["start_tick"] and
                prefill + setup + sum(steps) == end, f"{arm}: request boundary drift")
        targets = [(i, LAYERS, INPUT + i, True) for i in range(STEPS)]
        require([(x["token"], x["layer_count"], x["context_length"], x["complete"])
                 for x in result["workload_checks"]] == targets, f"{arm}: incomplete decode graph")
        count = result["pim_reference_checks"]
        require(count == {"gpu-only": 0, "paise": 192, "attacc": 384, "111": 192}[key],
                f"{arm}: unexpected FP16 reference coverage")
        if key == "attacc":
            require(manifest["variant"] == "as_av" and manifest["frontend"] == "dla"
                    and manifest["output_path"] == "active" and manifest["key_layout"] == "absent"
                    and not result["feedback"]["decisions"], "Wrong fixed run mode")
            port_run = arm
            observed, phase_ticks = test_port(csv_records(folder / "operators.csv"), result["placement"])
            require(sum(phase_ticks.values()) == sum(steps), "Fixed-placement phase sum does not close")
        else:
            earlier = historical[key]
            require((setup, steps, end) == (earlier["prep_ticks"], earlier["steps"], earlier["total_ticks"]),
                    f"{arm}: existing journal values would change")
        with np.load(folder / "numerical.npz", allow_pickle=False) as archive:
            prompt, tokens, logits = archive["prompt"], archive["tokens"], archive["logits"]
            require(prompt.shape == (BATCH, INPUT) and tokens.shape == (STEPS, BATCH)
                    and logits.shape[:2] == (STEPS, BATCH) and np.isfinite(logits).all()
                    and np.array_equal(logits.argmax(axis=-1), tokens), f"{arm}: invalid generation")
            this_prompt = sha256(prompt.tobytes()).hexdigest()
            require(prompt_hash is None or this_prompt == prompt_hash, f"{arm}: prompt differs")
            prompt_hash = this_prompt
            generations[key] = tokens
        raw_digests[key] = {f: digest(folder / f) for f in OUTPUTS}
        rows.append(dict(key=key, name=name, pim="GPU only" if key == "gpu-only" else "HBM2-PIM",
                         prefill_ticks=prefill, prep_ticks=setup, decode_ticks=sum(steps),
                         total_ticks=end, steps=steps, trace_calls=count, source=str(folder),
                         evidence="Functional decode"))
    for row in rows:
        row["decode_speedup"] = rows[0]["decode_ticks"] / row["decode_ticks"]
        row["total_speedup"] = rows[0]["total_ticks"] / row["total_ticks"]
    numeric = {f"{a}/{b}": int(np.count_nonzero(generations[a] == generations[b]))
               for i, a in enumerate(generations) for b in list(generations)[i+1:]}
    require(numeric["paise/111"] == 128 and numeric["gpu-only/111"] == 120,
            "Reference token histories differ from the previous audit")
    report = dict(
        status="passed", same_gpu_time=True, tick_hz=TICK_HZ, condition=old["condition"], rows=rows,
        hardware=dict(platform="HBM2-PIM", gpu=spec["gpu"], pim=pim, device_tck_ns=float(init_table["tCK"]),
                      sha256=digest(RUNTIME / HARDWARE), device_ini_sha256=digest(device_path),
                      system_ini_sha256=digest(RUNTIME / pim["system_ini"])),
        attacc_port=dict(scope="Fixed placement of both GEMVs on the common HBM2-PIM platform",
                         cross_head_pipeline=False, pim_softmax=False, dense_ffn_on_gpu=True,
                         layout="Common HBM2 K interleaving and column-sequential V",
                         overlap="Serial GPU/PIM placement arm", operations=observed, decode_category_ticks=phase_ticks, run=port_run),
        numerics=dict(prompt_sha256=prompt_hash, weights_sha256=gpu_manifest["weights_sha256"],
                      matching_positions=numeric, token_positions=STEPS*BATCH,
                      original_dtype="float16", all_logits_finite=True, decoding="greedy"),
        host_optimization=optimization, history_sha256=digest(history_file), files_sha256=raw_digests,
        native_project_head=gpu_manifest["git_head"], version="hbm2-controlled-v1",
    )
    with (RUN / "verified-horizontal-hbm2.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    fields = ("name", "pim", "prefill_ticks", "prep_ticks", "decode_ticks", "total_ticks",
              "prefill_ms", "prep_ms", "decode_ms", "total_ms", "decode_speedup", "total_speedup", "trace_calls")
    with (RUN / "horizontal-hbm2.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row | {f"{key}_ms": f"{row[key + '_ticks'] * 1000 / TICK_HZ:.9f}"
                                   for key in ("prefill", "prep", "decode", "total")})
    print(json.dumps({"status": report["status"], "rows": rows, "numerics": numeric}, indent=2))


if __name__ == "__main__":
    main()
