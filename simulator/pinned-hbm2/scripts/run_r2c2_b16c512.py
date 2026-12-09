#!/usr/bin/env python3
"""Register and execute the targeted B16/C512 experiment without changing baselines."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/lizr/software/venvs/research-base/bin/python"
sys.path.insert(0, str(ROOT / "scripts"))
from run_r2c2_matched import available, rss
from plot_r2c2_same_baseline_new_scheduler import verified_source


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def guard(out):
    before = json.loads((out / "provenance-before.json").read_text())
    for name, expected in before["original_runtime_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Original physical runtime changed: " + name)
    for name, expected in json.loads((out / "runtime.json").read_text()).items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen study source changed: " + name)
    return before


def prepare(out):
    if out.exists() or not out.is_relative_to(ROOT / "results"):
        raise ValueError("Fresh project results directory required")
    previous = json.loads((ROOT / "results/r2c2-matched-20261104/provenance-before.json").read_text())
    for name, expected in previous["original_runtime_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Original physical runtime changed: " + name)
    refs = json.loads((ROOT / "results/r2c2-closedloop-v4-20261030/references.json").read_text())
    reference = Path(refs["b16-c512-p1024"])
    cal = json.loads(reference.read_text())
    if cal["status"] != "passed" or cal["hardware_sha256"] != sha(ROOT / "configs/hardware/gpu_trace_512.json"):
        raise ValueError("Reference admission failed")
    cache = ROOT / "results/r2c2-closedloop-cache-validation-20261029/profiles"
    qualification = json.loads((cache.parent / "qualification.json").read_text())
    if qualification["status"] != "passed":
        raise ValueError("DLA cache not qualified")
    for name, expected in qualification["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("DLA source drift")
    evidence = {}
    for variant in ("fixed", "online"):
        p = ROOT / "results/r2c2-closedloop-v4-20261030/cases" / ("scale-b16-c512-s7-l80-e-99-" + variant)
        result, rows, manifest = verified_source(p, 16, 512, variant)
        evidence[variant] = dict(path=str(p), manifest=manifest, formal_ticks=result["formal_ticks"],
                                 input_sha256=result["input_sha256"], rows=len(rows))
    cases = [
        dict(name="b16-c512-s7-decision-w8-r32", seed=7, policy="probe_freeze"),
        dict(name="b16-c512-s11-online-r32", seed=11, policy="online"),
        dict(name="b16-c512-s11-decision-w8-r32", seed=11, policy="probe_freeze"),
    ]
    for c in cases:
        c.update(batch=16, context=512, capacity=1024, samples=32, bias=-0.99, epsilon=0.2)
    plan = dict(
        registered_at=stamp(), client_date="2026-11-07",
        purpose="Find and validate an improvement at batch16/context512",
        cases=cases, max_parallel_device_processes=2,
        common_conditions=dict(batch=16, context=512, capacity=1024, samples=32,
                               bias=-0.99, warmup=8, reference_training_seed=7),
        design_seed=7, validation_input_seed=11,
        primary_candidate="Decision stopping after a full 8-observation past-only latency range envelope separates GPU and PIM",
        candidate_window=8, candidate_max_probes=64,
        candidate_envelope="min/max of last8 completed PIM timings, expanded by twice range and one tick",
        candidate_estimator="Completed-window arithmetic mean replaces slow biased EMA transient",
        candidate_has_probability_guarantee=False,
        candidate_error_percentage_is_not_stopping_target=True,
        no_reference_or_injected_bias_in_stopping=True,
        no_extra_calibration_tasks=True,
        causal_primary="same-seed original online formal device time / candidate formal device time",
        paper_comparison="seed7 original fixed can be identified with resident Algorithm1 only after actual plan/path verification",
        host_comparison="Fresh paired host benchmark added serially to device model; no target-GPU controller claim",
        all_registered_cases_reported=True,
        scope="Fixed-context pretrained GPT2 layer0 fragment; no full model or scaling generalization",
        candidate_is_research_module_original_sources_unchanged=True)
    inputs = {}
    for seed in (7, 11):
        p = ROOT / "results/r2c2-closedloop-20261029/inputs" / ("seed" + str(seed) + ".npz")
        inputs[str(seed)] = dict(path=str(p), sha256=sha(p))
    names = [
        "src/paise/r2c2_decision_stop.py", "configs/gem5/r2c2_decision_stop.py",
        "scripts/run_r2c2_b16c512.py", "tests/test_r2c2_decision_stop.py",
        "tests/test_r2c2_decision_stop_logging.py", "src/paise/r2c2_warmstart.py", "tests/test_r2c2_warmstart.py",
        "src/paise/r2c2_matched.py", "src/paise/r2c2_epsilon.py",
        "src/paise/r2c2_feedback.py", "src/paise/r2c2_closedloop.py",
        "scripts/dla_profile_cache.py", "src/paise/paper.py", "src/paise/scheduler.py",
    ]
    out.mkdir()
    (out / "cases").mkdir()
    dump(out / "plan.json", plan)
    dump(out / "runtime.json", {name: sha(ROOT / name) for name in names})
    dump(out / "original-evidence.json", evidence)
    dump(out / "provenance-before.json", dict(
        at=stamp(), git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        original_runtime_sha256=previous["original_runtime_sha256"],
        reference=dict(path=str(reference), sha256=sha(reference)),
        inputs=inputs, cache=str(cache), cache_qualification_sha256=sha(cache.parent / "qualification.json"),
        python=sys.version, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    (out / "source").mkdir()
    for name in names:
        p = out / "source" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((ROOT / name).read_bytes())
    print("PREPARED", out, len(cases), flush=True)


def execute(out, c):
    before = guard(out)
    cell = out / "cases" / c["name"]
    if cell.exists():
        rec = json.loads((cell / "execution.json").read_text())
        if rec.get("exit_code") != 0:
            raise ValueError("Preserve failed/incomplete attempt: " + c["name"])
        for name, expected in rec["output_sha256"].items():
            if sha(cell / name) != expected:
                raise ValueError("Changed completed result")
        return dict(case=c["name"], reused=True, status="passed")
    cell.mkdir()
    inp = before["inputs"][str(c["seed"])]
    ref = before["reference"]
    if sha(inp["path"]) != inp["sha256"] or sha(ref["path"]) != ref["sha256"]:
        raise ValueError("Input changed")
    cmd = [str(ROOT / "vendor/gem5-pim/build/X86/gem5.opt"), "--outdir=" + str(cell / "m5out"),
           str(ROOT / "configs/gem5/r2c2_decision_stop.py"),
           "--root", str(ROOT), "--input", inp["path"], "--reference", ref["path"], "--output", str(cell)]
    for key in ("policy", "batch", "context", "capacity", "seed", "samples", "bias", "epsilon"):
        cmd += ["--" + key, str(c[key])]
    cmd += ["--max-probes", "64"]
    env = {**os.environ, "PAISE_DLA_PROFILE_CACHE": before["cache"], "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    if available() < 1400 * 1024**2:
        raise RuntimeError("Insufficient memory before launch")
    start = time.monotonic()
    record = dict(started_at=stamp(), argv=cmd, cwd=str(ROOT), case=c, exit_code=None,
                  runtime=json.loads((out / "runtime.json").read_text()), input_sha256=inp["sha256"],
                  reference_sha256=ref["sha256"], timeout_seconds=14400)
    peak = 0
    outcome = "completed"
    with (cell / "stdout.log").open("wb") as log, (cell / "memory.csv").open("w", newline="") as mf:
        writer = csv.writer(mf)
        writer.writerow(["wall_seconds", "rss_bytes", "available_bytes"])
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        record["pid"] = proc.pid
        dump(cell / "execution.json", record)
        while proc.poll() is None:
            elapsed = time.monotonic() - start
            mem = available()
            resident = rss(proc.pid)
            peak = max(peak, resident)
            writer.writerow([elapsed, resident, mem])
            mf.flush()
            if elapsed > 14400 or resident > 3.8 * 1024**3 or mem < 512 * 1024**2:
                outcome = "resource_guard"
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                break
            time.sleep(2)
        rc = proc.wait()
    names = ["result.json", "observations.csv", "steps.csv", "events.jsonl", "paper-decisions.json",
             "theory-before-sampling.json", "m5out/dla-cache-audit.json", "m5out/stats.txt"]
    record.update(exit_code=rc, outcome=outcome, ended_at=stamp(), wall_seconds=time.monotonic()-start,
                  peak_rss_bytes=peak, output_sha256={name:sha(cell/name) for name in names if (cell/name).is_file()})
    dump(cell / "execution.json", record)
    if rc:
        raise RuntimeError("Simulation failed " + c["name"])
    result = json.loads((cell / "result.json").read_text())
    if result["status"] != "passed" or result["total_ticks"] != result["exclusive_sum_ticks"]:
        raise ValueError("Invalid result")
    print("CASE_COMPLETE", c["name"], round(record["wall_seconds"], 2), flush=True)
    return dict(case=c["name"], status="passed", wall_seconds=record["wall_seconds"])


def run(out):
    guard(out)
    plan = json.loads((out / "plan.json").read_text())
    done, failures = [], []
    def save(status):
        dump(out / "collector.json", dict(status=status, at=stamp(), planned=len(plan["cases"]),
                                         completed=len(done), done=done, failures=failures))
    save("running")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(execute, out, c): c for c in plan["cases"]}
        for future in concurrent.futures.as_completed(tasks):
            c = tasks[future]
            try:
                done.append(future.result())
            except Exception as error:
                failures.append(dict(case=c["name"], error=repr(error)))
                print("CASE_FAILED", c["name"], repr(error), flush=True)
            save("running")
    guard(out)
    save("passed" if not failures and len(done)==len(plan["cases"]) else "failed")
    if failures:
        raise RuntimeError(str(failures))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.stage == "prepare":
        prepare(out)
    else:
        run(out)


if __name__ == "__main__":
    main()
