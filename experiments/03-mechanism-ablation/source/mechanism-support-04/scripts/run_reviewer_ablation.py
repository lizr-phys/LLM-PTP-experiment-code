#!/usr/bin/env python3
"""Prepare and execute a fixed, serial full-model ablation campaign."""
import argparse
from datetime import datetime, timezone
import os
import fcntl
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from prepare_reviewer_ablation_profiles import ROOT, read, sha
from run_ablation_research_jobs import available, rss

PYTHON = "/home/lizr/software/venvs/research-base/bin/python"
ASSUMPTIONS = ROOT / "configs/experiments/joint-prototype-fixture-20261105.json"
CACHE_SOURCES = (
    ROOT / "results/ablation-pilot-20261104/dla-cache",
    ROOT / "results/r2c2-closedloop-cache-validation-20261029/profiles",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def arms_for(stage):
    arms = []

    def add(batch, a, b, c, label, bias=0, **extra):
        arms.append(dict(id=f"b{batch}-{label}", batch=batch, A=a, B=b, C=c,
                         bias=bias, **extra))

    if stage == "qualification":
        add(1, True, False, False, "atu")
        add(4, True, False, False, "atu")
        add(8, True, True, True, "full-stress", -0.99)
    elif stage == "main":
        for batch in (1, 4, 8):
            add(batch, True, False, False, "atu")
            add(batch, False, False, False, "static-dla",
                match_placement=f"b{batch}-atu")
            add(batch, True, True, False, "atu-feedback")
            add(batch, True, False, True, "atu-remap")
            add(batch, True, True, True, "full")
    elif stage == "stress":
        add(8, True, False, False, "atu", -0.99)
        add(8, False, False, False, "static-dla", -0.99, match_placement="b8-atu")
        add(8, True, True, False, "atu-feedback", -0.99)
        add(8, True, False, True, "atu-remap", -0.99)
        add(8, True, True, True, "full", -0.99)
        add(8, True, False, False, "original-atu", -0.99, atu_path="original",
            match_placement="b8-atu")
    return arms


def prepare(out, stage):
    out.mkdir(exist_ok=False)
    study = out.parent
    profiles = study / "pim-profiles.json"
    assumptions = read(ASSUMPTIONS)
    assumptions["input_length"] = 512
    assumptions["output_length"] = 3 if stage == "qualification" else 16
    if stage == "qualification":
        assumptions["C_fixture"].update(trigger_after_token=0, copy_chunk_words=256)
    assumptions["C_fixture"]["source"] = "V0, grain containing first row at position 512"
    assumptions["B_assumptions"]["rule"] = (
        "Explicit per-call R2C2 cost specialization: choose PIM iff eta*P0<G."
        " Eta state is per layer/operator. Observe only completed PIM service."
        " Static comparator uses the same P0 with eta=1."
    )
    assumptions["B_assumptions"]["paper_rule_selected"] = False
    assumptions["arms"] = arms_for(stage)
    assumptions["comparison_scope"] = (
        "ATU, ATU+feedback, ATU+remapping fixture, all enabled; "
        "plus the same-placement DLA static comparator"
    )
    assumptions["A_assumptions"]["streamed_optimization"] = (
        "Write each final word once. Reuse packed K broadcast templates. "
        "Include all padding, staged bytes, consumed bytes and block descriptors."
    )
    assumptions["baseline_identity"] = (
        "DLA with the same frozen resident-KV placement as the ATU-only arm. "
        "Choice uses common shape-wise PIM/GPU estimates from independent traces."
    )
    assumptions["C_scope"] = "Authorized fixture, preserving channel, bank and column."
    assumptions["evaluation_service"] = "Historical native phase medians at the same batch, capacity and initial context"
    assumptions["profiles"] = str(profiles)
    assumptions["profiles_sha256"] = sha(profiles)
    assumptions["cache_directory"] = str(study / "dla-profiles")
    assumptions["prefix_directory"] = str(study / "prefixes")
    assumptions["created_utc"] = utc()
    protected = read(study / "before.json")["protected_sha256"]
    for path, expected in protected.items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Pre-existing source or report changed: {path}")
    frozen = {path: expected for path, expected in protected.items()
              if path.startswith(("src/paise/", "configs/hardware/", "configs/models/",
                                  "configs/experiments/")) or
              path in ("tests/replay_pim_fp16.py", "scripts/dla_profile_cache.py")}
    for path in (
        "src/paise/atu_streaming.py", "src/paise/ablation_reviewer.py",
        "scripts/prepare_reviewer_ablation_profiles.py",
        "scripts/run_reviewer_ablation_arm.py", "scripts/run_reviewer_ablation.py",
    ):
        frozen[path] = sha(ROOT / path)
    assumptions["frozen_sources"] = frozen
    save(out / "plan.json", assumptions)
    # Local copies keep the earlier immutable study cache and shared cache out
    # of the write path. The DLA cache verifies every profile's full signature.
    cache = Path(assumptions["cache_directory"])
    cache.mkdir(exist_ok=True)
    for directory in CACHE_SOURCES:
        for path in directory.glob("*.json"):
            dest = cache / path.name
            if not dest.exists():
                shutil.copyfile(path, dest)
            elif sha(path) != sha(dest):
                raise ValueError(f"DLA profile differs across copies: {path.name}")
    print("PREPARED", out, "arms", len(assumptions["arms"]), flush=True)


def run(out):
    plan_path = out / "plan.json"
    plan = read(plan_path)
    before = sha(plan_path)
    with (out / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in plan["arms"]:
            case = out / "cases" / arm["id"]
            receipt = out / f'{arm["id"]}-execution.json'
            if receipt.exists():
                previous = read(receipt)
                if (previous["exit_code"] != 0 or previous["plan_sha256"] != before or
                        any(sha(path) != expected for path, expected in previous["artifacts"].items())):
                    raise ValueError(f"Previous execution failed or changed: {receipt}")
                continue
            if case.exists():
                raise ValueError(f"Incomplete case at {case}; preserve then diagnose")
            if available() < 1536 * 1024:
                raise RuntimeError("Insufficient free memory before launch")
            argv = [PYTHON, "-B", str(ROOT / "scripts/run_reviewer_ablation_arm.py"),
                    "--plan", str(plan_path), "--arm", arm["id"], "--output", str(case)]
            log = out / f'{arm["id"]}.log'
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
            t0 = time.monotonic()
            started = utc()
            peak_rss = 0
            min_available = available()
            abort = None
            print("START", arm["id"], flush=True)
            with log.open("x") as handle:
                child = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=handle,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                while child.poll() is None:
                    peak_rss = max(peak_rss, rss(child.pid))
                    current = available()
                    min_available = min(min_available, current)
                    if current < 768 * 1024 or time.monotonic() - t0 > 2700:
                        abort = "memory or elapsed-time guard"
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                        break
                    time.sleep(2)
            files = ("result.json", "numerical.npz", "operators.csv", "components.csv",
                     "tokens.csv", "decisions.csv", "dla-cache-audit.json")
            artifacts = {str(case / name): sha(case / name) for name in files
                         if (case / name).is_file()}
            save(receipt, dict(
                argv=argv, exit_code=child.returncode, pid=child.pid, log=str(log),
                plan_sha256=before, started_utc=started, ended_utc=utc(),
                wall_seconds=time.monotonic()-t0, peak_rss_kib=peak_rss,
                minimum_available_kib=min_available, termination=abort, artifacts=artifacts,
            ))
            if child.returncode != 0 or abort or len(artifacts) != len(files):
                raise RuntimeError(f"Case failed: {receipt}")
            print("PASS", arm["id"], read(case / "result.json")["timing"]["simulated_ticks"],
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("qualification", "main", "stress"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "results") or args.run == bool(args.stage):
        parser.error("Choose exactly one of --stage or --run under the research results")
    if args.stage:
        prepare(out, args.stage)
    else:
        run(out)


if __name__ == "__main__":
    main()
