"""Continue the existing exact layer checkpoints with approved host caching."""
import argparse
import json
from pathlib import Path
from runpy import run_path

from host_linear_cache import LinearConversions
from llama_layer_replay import HERE, driver


def run(seed, output, stamp):
    if output.resolve() != HERE / f"full-seed-{seed}" or "/" in stamp or "\\" in stamp:
        raise ValueError("One output lock is required for the original replay directory")
    adapter = HERE / "host_linear_cache.py"
    qualify_file = HERE / "full-layer-cache-check.json"
    qualify = json.loads(qualify_file.read_text())
    if (qualify["status"]!="passed" or not qualify["numerical_bitwise_match"] or
            not qualify["same_per_step_device_ledger"] or
            qualify["adapter_sha256"]!=driver["fingerprint"](adapter)):
        raise ValueError("Host acceleration requires a matching full paired layer")
    entry = run_path(str(HERE/"run-llama-replay.py"))["main"]
    # Use the same original replay entry, checkpoint format and numerical rules.
    checkpoint = output/"last-complete-layer.npz"
    if checkpoint.is_file():
        _,_,_,before = entry.__globals__["read_state"](checkpoint)
        previous_layers = before["native_layers"]+len(before["replayed_layers"])
        before_hash = driver["fingerprint"](checkpoint)
        del before
    else:
        previous_layers = None
        before_hash = None
    receipt = dict(status="starting",seed=seed,resume_checkpoint_sha256=before_hash,
                   resume_completed_layers=previous_layers,
                   host_adapter_sha256=qualify["adapter_sha256"],
                   qualification_sha256=driver["fingerprint"](qualify_file),
                   reference_driver_sha256=driver["fingerprint"](HERE/"run-llama-replay.py"))
    status = HERE/f"full-seed-{seed}.{stamp}.host-adapter.json"
    driver["atomic_json"](status,receipt)

    prefill = driver["prefill_layer"]
    finish = entry.__globals__["finalize"]
    conversions = LinearConversions()

    def one_layer(*args, **kwargs):
        # Hold only weights whose conversions can serve the current model layer.
        conversions.clear()
        return prefill(*args, **kwargs)

    def full_output(*args, **kwargs):
        conversions.clear()
        return finish(*args, **kwargs)

    driver["prefill_layer"] = one_layer
    entry.__globals__["finalize"] = full_output
    try:
        with conversions.install():
            entry(seed,output,False)
    finally:
        driver["prefill_layer"] = prefill
        entry.__globals__["finalize"] = finish
    receipt.update(status="passed",host_cache_hits=conversions.hit,host_cache_misses=conversions.miss,
                   host_cache_peak_bytes=conversions.peak_bytes,
                   full_report_sha256=driver["fingerprint"](output/"comparison.json"))
    driver["atomic_json"](status,receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(88201,88219),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stamp",required=True)
    a = p.parse_args()
    run(a.seed,a.output,a.stamp)

