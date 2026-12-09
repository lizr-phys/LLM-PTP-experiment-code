"""Qualify the host conversion cache with a whole Llama layer and both paths."""
import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from host_linear_cache import LinearConversions
from llama_layer_replay import ARMS, FROZEN, HERE, driver, layer_decode

DIGEST = FROZEN.full.digest


def load(path):
    return json.loads(path.read_text())


def signature(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def run(seed, output):
    publication = load(HERE / "native-layer-timing.json")
    microtest = load(HERE / "blas-shape-check.json")
    if not microtest["all_cache_bitwise_match"] or len(microtest["rows"]) != 15:
        raise ValueError("Missing same-shape linear numeric checks")
    source, = [x for x in publication["checkpoints"] if x["seed"] == seed]
    args = argparse.Namespace(**publication["shape"], seed=seed)
    layer = source["native_layers"]
    record = load(HERE / f"full-seed-{seed}" / f"layer-{layer+1:02d}.json")
    file = HERE / source["path"]
    if signature(file) != source["sha256"] or record["layer_index"] != layer:
        raise ValueError("Unmatched input checkpoint")
    with np.load(file, allow_pickle=False) as f:
        prefix, current = f["prefill"], [f["original"], f["candidate"]]

    spec = driver["SPECS"][driver["MODEL"]]
    spec_one = replace(spec,layers=1)
    hw = driver["Hardware"](driver["HARDWARE"])
    control = driver["make_admission"](spec,hw,args)
    model = driver["Transformer"](spec,seed=args.weight_seed,cache_bytes=480_000_000)
    seen = {}
    metrics = {}
    cache = LinearConversions()
    begin = monotonic()
    with cache.install():
        cpu = process_time()
        wall = monotonic()
        kv, next_prefix = driver["prefill_layer"](model,spec_one,args,prefix,layer)
        metrics["prefill"] = {"cpu_s":process_time()-cpu,"wall_s":monotonic()-wall}
        initial = kv.k.copy(), kv.v.copy()
        digest = DIGEST(*initial)
        print(f"Cached prefill completed in {metrics['prefill']['wall_s']:.2f}s",flush=True)
        order = (0,1) if (layer+seed)%2==0 else (1,0)
        for i in order:
            np.copyto(kv.k,initial[0])
            np.copyto(kv.v,initial[1])
            arm = ARMS[i]
            cpu = process_time()
            wall = monotonic()
            current[i],seen[arm] = layer_decode(
                model,spec_one,hw,args,kv,current[i],layer,arm,control,
                publication["layer_device_receipt"][arm])
            metrics[arm] = {"cpu_s":process_time()-cpu,"wall_s":monotonic()-wall}
    tensors = [DIGEST(x) for x in (next_prefix,*current)]
    if (tensors != record["activation_sha256"] or digest != record["initial_kv_sha256"] or
            seen != record["packed_queries"]):
        raise ValueError("Whole-layer execution changed after reusing the conversion")
    result = dict(status="passed",scope="One complete numeric Llama layer, 32 positions per arm",
                  batch=args.batch, initial_context=args.context, output_steps=args.steps,
                  layer=layer+1, seed=seed, numerical_bitwise_match=True, activation_sha256=tensors,
                  prefix_kv_sha256=digest, packed_queries=seen, same_per_step_device_ledger=True,
                  wall_s=monotonic()-begin, phase_time=metrics,
                  cache_hits=cache.hit,cache_misses=cache.miss,peak_cached_bytes=cache.peak_bytes,
                  adapter_sha256=signature(HERE/"host_linear_cache.py"))
    with output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(88201,),required=True)
    args = p.parse_args()
    run(args.seed,args.output)

