"""Run the missing switch cells and a pure GPU arm in the pinned runtime."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_inputs(repo):
    preflight = repo / "results/ablation-reviewer-baseline-20261119/preflight.json"
    study = read_json(preflight)
    source = Path(study["output"]) / "manifest.json"
    zero_path = repo / "results/ablation-reviewer-baseline-20261119/verified-baseline.json"
    expected = read_json(zero_path)["baseline_execution"]["receipts"]["manifest.json"]
    if sha256(source) != expected:
        raise ValueError("000 manifest changed")
    for name, entry in study["inputs"].items():
        if sha256(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Pinned input changed: {name}")
    return read_json(source), expected


def run(repo, out, baseline, tag, overrides):
    argv = list(baseline["argv"])
    assert argv[0].endswith("/scripts/run_active_paise.py")
    for option, value in {**overrides, "--output": str(out / tag)}.items():
        argv[argv.index(option) + 1] = value
    cmd = [sys.executable, "-u", "-B", *argv]
    resources = out / f"{tag}.resources.txt"
    command_file = out / f"{tag}.command"
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    command_file.write_text("cd " + shlex.quote(str(repo)) +
                            "\nexport OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1\n" +
                            "exec " + shlex.join(cmd) + "\n", encoding="utf-8")
    print(tag, "START", datetime.now().astimezone().isoformat(), flush=True)
    with (out / f"{tag}.log").open("xb") as log:
        status = subprocess.run(["/usr/bin/time", "-v", "-o", str(resources), *cmd],
                                cwd=repo, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                check=False).returncode
    (out / f"{tag}.exit").write_text(f"{status}\n", encoding="utf-8")
    print(tag, "END", status, datetime.now().astimezone().isoformat(), flush=True)
    return status


def main():
    repo, out = (Path(name).resolve() for name in sys.argv[1:3])
    baseline, digest = lock_inputs(repo)
    variants = {
        "gpu-only": {"--variant": "gpu_only", "--key-layout": "absent"},
        "010": {"--feedback": "algorithm1_subtract"},
        "001": {"--key-layout": "migrate"},
    }
    requested = sys.argv[3:] or list(variants)
    (out / "launch.json").write_text(json.dumps({
        "requested": requested, "weights_sha256": baseline["weights_sha256"],
        "reference_manifest_sha256": digest, "flags": variants,
    }, indent=2) + "\n", encoding="utf-8")
    codes = [run(repo, out, baseline, tag, variants[tag]) for tag in requested]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
