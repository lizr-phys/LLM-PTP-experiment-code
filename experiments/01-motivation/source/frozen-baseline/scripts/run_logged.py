#!/usr/bin/env python3
"""Run one bounded Linux command and preserve reproducibility evidence."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def capture(argv, cwd):
    try:
        result = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                errors="replace", timeout=15)
        return {"exit_code": result.returncode, "output": result.stdout}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"exit_code": None, "output": str(exc)}


def git_state(directory):
    return {"directory": str(directory),
            "head": capture(["git", "rev-parse", "HEAD"], directory),
            "branch": capture(["git", "branch", "--show-current"], directory),
            "status": capture(["git", "status", "--porcelain=v1"], directory),
            "diff": capture(["git", "diff", "--stat"], directory)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cwd", default=".")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0,
                        help="recorded; command must consume seed itself if stochastic")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Compiling/testing/experiments must run on Ubuntu through SSH")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("label must contain only ASCII letters, digits, '_' or '-'")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command after -- is required")
    cwd = (ROOT / args.cwd).resolve()
    if not cwd.is_relative_to(ROOT) or not cwd.is_dir():
        parser.error("cwd must be an existing directory inside PAISE")

    started = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    run_dir = ROOT / "results" / (started.strftime("%Y%m%dT%H%M%S%f") + "-" + args.label)
    run_dir.mkdir(parents=True)
    metadata = {"schema_version": 1, "started_at": started.isoformat(),
                "timezone": "Asia/Shanghai", "argv": command, "cwd": str(cwd),
                "timeout_seconds": args.timeout, "seed": args.seed,
                "seed_consumption": "command responsibility; deterministic probes use no RNG",
                "python": sys.version, "runner_sha256": sha256(Path(__file__)),
                "git": [], "config": None}
    for relative in (".", "vendor/gem5-pim", "vendor/gem5-pim/ext/pimsim/PIMSimulator"):
        directory = ROOT / relative
        if directory.is_dir():
            metadata["git"].append(git_state(directory))
    metadata["tools"] = {
        name: capture(argv, cwd) for name, argv in {
            "kernel": ["uname", "-a"], "compiler": ["g++", "--version"],
            "scons": ["scons", "--version"], "git": ["git", "--version"]
        }.items()
    }
    metadata["project_input_sha256"] = {
        str(path.relative_to(ROOT)): sha256(path)
        for directory in (ROOT / "scripts", ROOT / "tests", ROOT / "configs", ROOT / "src")
        for path in directory.rglob("*")
        if path.is_file() and path.suffix in {".py", ".c", ".cpp", ".h", ".hh", ".json", ".ini", ".ps1"}
    }
    if (ROOT / "CMakeLists.txt").is_file():
        metadata["project_input_sha256"]["CMakeLists.txt"] = sha256(ROOT / "CMakeLists.txt")
    if args.config:
        config = args.config.resolve()
        metadata["config"] = {"path": str(config), "sha256": sha256(config),
                              "content": json.loads(config.read_text(encoding="utf-8"))}
        (run_dir / "config.json").write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    # Preserve actual source changes, beyond a summary of working-tree status.
    for index, state in enumerate(metadata["git"]):
        patch = capture(["git", "diff", "HEAD", "--binary"], state["directory"])
        (run_dir / f"source-{index}.patch").write_text(patch["output"], encoding="utf-8")
    meta_path = run_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    begin = time.monotonic()
    exit_code = 125
    outcome = "launch_failed"
    with (run_dir / "stdout.log").open("wb") as log:
        try:
            process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env={**os.environ,
                                       "PYTHONUNBUFFERED": "1"})
            try:
                exit_code = process.wait(timeout=args.timeout)
                outcome = "completed"
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                exit_code = 124
                outcome = "timeout"
        except OSError as exc:
            log.write(str(exc).encode("utf-8"))
        finally:
            metadata.update({"exit_code": exit_code, "outcome": outcome,
                             "wall_seconds": time.monotonic() - begin,
                             "ended_at": dt.datetime.now(started.tzinfo).isoformat()})
            meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXIT_CODE={exit_code} OUTCOME={outcome}", flush=True)
    return exit_code if exit_code >= 0 else 128 - exit_code


if __name__ == "__main__":
    raise SystemExit(main())
