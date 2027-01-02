"""Native PIM service samples with the LLM-PTP ATU and compact output path."""
import argparse
from collections import Counter
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path("/home/lizr/projects/PAISE")
sys.path.insert(0, str(ROOT / "src"))

from paise.active_study import ATTENTION, ActiveStudyExecutor
from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout, Layout
from paise.model import KVCache, SPECS, softmax
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


LIBRARY = ROOT / "build/active-remap/libpaise_study.so"
HARDWARE = ROOT / "configs/hardware/gpu_trace_iccd_1000.json"
ATU_CONFIG = ROOT / "configs/experiments/ablation_iccd_20261117.json"


def load_atu():
    config = json.loads(ATU_CONFIG.read_text())
    for v in config.values():
        if isinstance(v, dict) and "word_queue_depth" in v:
            return v
    raise ValueError(f"Could not find existing ATU parameters in {ATU_CONFIG}")


def shape(text):
    try:
        b, c, k = map(int, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Shape must be B:C:capacity") from error
    if b <= 0 or c <= 0 or k < c:
        raise argparse.ArgumentTypeError("Need 0 < B, 0 < C <= capacity")
    return b, c, k


def elapsed_categories(stats, start):
    parts = Counter()
    cursor = start
    for event in stats.events:
        if event["start_tick"] != cursor:
            raise ValueError(f"Timeline not contiguous at {event['name']}")
        cursor = event["end_tick"]
        parts[event["category"]] += event["duration_ticks"]
    if cursor != stats.backend.now():
        raise ValueError("Missing device time")
    return dict(parts)


def choose_layouts(spec, hw, batch, capacity):
    return {
        ATTENTION[0]: Layout(batch*spec.heads, capacity, spec.head_dim, hw.pim["channels"], 4),
        ATTENTION[1]: ColumnSequentialLayout(batch*spec.heads, spec.head_dim, capacity, hw.pim["channels"], 1),
    }


def sample(hw, spec, atu, extent, samples, seed, path):
    batch, context, capacity = extent
    if capacity > spec.max_sequence:
        raise ValueError("Capacity exceeds real model positions")
    h, d = spec.heads, spec.head_dim
    rng = np.random.default_rng(seed)
    # Capacities receive the same live KV, queries and update tokens.
    kv_shape = (batch, h, context, d)
    q_shape = (samples, batch, h, 1, d)
    tensors = [(rng.standard_normal(dims, dtype=np.float32)*.125).astype(np.float16)
               for dims in (kv_shape, kv_shape, q_shape, q_shape, q_shape)]
    key, value, query, new_k, new_v = tensors
    fixture = hashlib.sha256()
    for array in tensors:
        fixture.update(memoryview(array).cast("B"))
    path.mkdir()
    started = time.monotonic()
    backend = StudyBackend(hw, ROOT, LIBRARY)
    try:
        stats = Statistics(backend)
        exe = ActiveStudyExecutor(spec, hw, backend, stats, "paise", batch, context, "as_av", capacity,
                                  frontend="atu_forward", output_path="active", atu_parameters=atu,
                                  verify_pim=True)
        layouts = choose_layouts(spec, hw, batch, capacity)
        layout_rows = {n:lay.span_rows for n,lay in layouts.items()}
        cache = KVCache(spec, batch, capacity)
        cache.length = context-1
        cache.k[0, :, :, :context-1] = key[:, :, :context-1]
        cache.v[0, :, :, :context-1] = value[:, :, :context-1]
        exe.plan = {0: dict.fromkeys(ATTENTION, "pim")}
        exe.layouts = {(0,n):l for n,l in layouts.items()}
        exe.set_phase("initialization")
        initialization = {}
        for index, name in enumerate(ATTENTION):
            layout = layouts[name]
            source = key if index == 0 else value
            if index == 0:
                padded = np.zeros((batch*h, capacity, d), np.float16)
                padded[:, :context-1] = source[:, :, :context-1].reshape(batch*h, context-1, d)
            else:
                padded = np.zeros((batch*h, d, capacity), np.float16)
                padded[:, :, :context-1] = source[:, :, :context-1].reshape(batch*h, context-1, d).transpose(0,2,1)
            layout.pack(padded)
            stats.events.clear()
            start = backend.now()
            # Initial DLA uses the repository's architectural byte/ALU model.
            # Its setup cost is separate from native measured PIM service.
            prep = hw.dla(batch*h*(context-1)*d*2, layout.image.size, layout.physical_bytes)
            stats.gpu(name+".pack", "dla", 0, prep)
            exe.io_event(name+".load", "transfer", 0, lambda: backend.load(f"0.{name}",layout), kind="load")
            stats.gpu(name+".map", "atu_setup", 0, exe.atu.install_cost([layout]))
            initialization["AS" if index == 0 else "AV"] = elapsed_categories(stats, start)
        rows = []
        for token in range(samples):
            exe.set_phase("decode", token)
            stats.events.clear()
            start = backend.now()
            k, v = new_k[token], new_v[token]
            active_k, active_v = cache.write(0,k,v,context-1)
            exe.kv_update(0,k,v,context-1,cache)
            elapsed_categories(stats,start)
            canonical = sum(e["duration_ticks"] for e in stats.events if e["name"] == "kv.canonical")
            maintenance = [sum(e["duration_ticks"] for e in stats.events
                               if e["name"].startswith(f"kv.{letter}.")) for letter in ("k","v")]
            if sum(maintenance) + canonical != backend.now()-start:
                raise ValueError("KV costs failed to close")
            prob = None
            for index, op in enumerate(("AS","AV")):
                stats.events.clear()
                start = backend.now()
                if index == 0:
                    out = exe.scores(0,active_k,query[token])
                    exact = np.einsum("bhsd,bhtd->bhts",active_k.astype(np.float32),
                                      query[token].astype(np.float32),optimize=True)
                    prob = softmax((out.astype(np.float32)/np.sqrt(d)).astype(np.float16),
                                   np.ones((1,1,1,context),dtype=bool))
                else:
                    out = exe.values(0,active_v,prob)
                    exact = np.einsum("bhts,bhsd->bhtd",prob.astype(np.float32),
                                      active_v.astype(np.float32),optimize=True)
                physical = elapsed_categories(stats,start)
                error = float(np.max(np.abs(out.astype(np.float32)-exact)))
                if not np.allclose(out,exact,atol=.004,rtol=.02):
                    raise ValueError(f"GPU reference exceeds tolerance at {op}: {error}")
                kv = batch*h*context*d
                counts = (kv+batch*h*d,batch*h*context) if index==0 else (kv+batch*h*context,batch*h*d)
                gpu = hw.cost(2*counts[0],2*counts[1],3*kv,(counts[1]+3)//4).upper_ticks
                rows.append(dict(step=token,operator=op,pim_ticks=sum(physical.values()),gpu_ticks=gpu,
                                 kv_mirror_ticks=maintenance[index],canonical_kv_ticks=canonical if index==0 else 0,
                                 max_fp32_error=error,**{cat:physical.get(cat,0) for cat in
                                                          ("pim_compute","transfer","sync","fused_reduce","atu","dla")}))
        with (path / "native.csv").open("x", newline="") as output:
            writer = csv.DictWriter(output,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        status = dict(status="passed",model=spec.name,batch=batch,context=context,capacity=capacity,
                      seed=seed,input_sha256=fixture.hexdigest(),samples=samples,tick_hz=hw.tick_hz,
                      numerical_checks=exe.pim_reference_checks,layout_rows=layout_rows,
                      initialization=initialization,wall_seconds=time.monotonic()-started,
                      scope="One layer, native PIM plus modeled GPU/ATU; independent timing sample")
        (path / "summary.json").write_text(json.dumps(status,indent=2)+"\n")
        print(f"NATIVE_PASS {spec.name} B{batch} C{context} K{capacity} {status['wall_seconds']:.1f}s",flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(SPECS), required=True)
    parser.add_argument("--shape", action="append", type=shape, required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError("Take at least one real sample")
    spec = replace(SPECS[args.model], layers=1)
    hw = Hardware(HARDWARE)
    atu = load_atu()
    args.output.mkdir(parents=True, exist_ok=False)
    for dims in args.shape:
        batch, context, capacity = dims
        sample(hw, spec, atu, dims, args.samples, args.seed,
               args.output/f"b{batch}-c{context}-k{capacity}")


if __name__ == "__main__":
    main()
