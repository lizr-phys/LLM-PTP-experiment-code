#!/usr/bin/env python3
"""Locate the ATU bottleneck and quantify signed gains under matched assumptions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout, Layout
from paise.atu_streaming import StreamedAtuIngress


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DirectAtuBounds(StreamedAtuIngress):
    """A lower-work architecture variant, with phased local resource accounting.

    Per-word assembly holds a 64B double buffer and transmits one address/mask
    descriptor with each complete update. It avoids a full image of temporary
    aligned sparse updates. Transfer and merge remain the existing operations.
    """

    def stream_cost(self, source_bytes, lanes, staged_bytes, emitted_bytes,
                    metadata_bytes, lookups):
        p = self.p
        if emitted_bytes % 32:
            raise ValueError("Only complete word output is supported")
        words = emitted_bytes // 32
        chunks = math.ceil(emitted_bytes / p["streaming_buffer_bytes"])
        # Source reads and the required descriptors remain serialized with
        # the local pipeline since they share the existing GPU source bus.
        source_ticks = math.ceil(source_bytes * self.hw.tick_hz /
                                 (self.hw.gpu["memory_bandwidth_GBs"] * 1e9))
        local_bytes = emitted_bytes + metadata_bytes
        port_cycles = math.ceil(local_bytes / p["local_buffer_bytes_per_cycle"])
        route_cycles = math.ceil(lanes / p["routed_fp16_lanes_per_cycle"])
        lookup_cycles = math.ceil(lookups / p["lookup_ports"]) * p["lookup_latency_cycles"]
        # One word register feeds a two-stage ready/valid stream. Entry
        # generation, lane selection and emission can overlap across words.
        # Fill and drain cost one first service from each stage per block.
        fill_cycles = min(words, chunks) * (p["lookup_latency_cycles"] + 2)
        cycles = (max(port_cycles, route_cycles, lookup_cycles) + fill_cycles +
                  chunks * self.hw.gpu["descriptor_words"] *
                  self.hw.gpu["descriptor_word_cycles"])
        return dict(ticks=cycles * self.cycle_ticks + source_ticks,
                    local_bytes=local_bytes, lanes=lanes, lookups=lookups,
                    words=words, metadata_bytes=metadata_bytes,
                    model="explicit direct-issue pipeline assumption")

    def input(self, layout, active):
        bytes_out = layout.physical_rows // 64 * layout.physical_cols * 2
        lanes = layout.matrices * active
        return self.stream_cost(lanes*2, lanes, 0, bytes_out, 0,
                                math.ceil(bytes_out/self.p["management_granularity_bytes"]))

    def update(self, layout, position, values, kind, cached_coordinates):
        if cached_coordinates is None:
            words, masks, _ = layout.k_update(position, values) if kind == "k" \
                else layout.v_update(position, values)
            if len(words) != len(masks):
                raise ValueError("Missing mask")
        else:
            words = cached_coordinates
        grain_span = self.p["management_granularity_bytes"] // 32
        lookups = len({word // grain_span for word in words})
        return self.stream_cost(values.nbytes, values.size, 0,
                                len(words)*32, len(words)*10, lookups), words


def main():
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    source = args.study/"stress-01"
    plan = read(source/"plan.json")
    case = source/"cases/b8-atu"
    baseline = source/"cases/b8-static-dla"
    stats = rows(case/"operators.csv")
    reference = rows(baseline/"operators.csv")
    hw = Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    kv = plan["pim_kv_capacity"]
    batch = 8
    layouts = {
        "k": Layout(batch*12, kv, 64, hw.pim["channels"], 4),
        "v": ColumnSequentialLayout(batch*12, 64, kv, hw.pim["channels"], 1),
    }
    values = np.zeros((batch*12, 64), dtype=np.float16)
    relevant = {"as.input", "av.input", "kv.k.index", "kv.v.index"}
    matching = {
        (int(e["token"]), int(e["layer"]), e["name"]): int(e["duration_ticks"])
        for e in reference if e["phase"] == "decode" and e["name"] in relevant
    }
    cases = []
    word_cache = {}
    for lanes, local in ((16, 64), (16, 128), (32, 64), (32, 128), (64, 256)):
        config = dict(plan["A_assumptions"], routed_fp16_lanes_per_cycle=lanes,
                      local_buffer_bytes_per_cycle=local)
        model = DirectAtuBounds(hw, config)
        totals = dict(old=0, software=0, direct=0)
        by_kernel = {name: dict(old=0, software=0, direct=0) for name in relevant}
        count = 0
        for row in stats:
            name = row["name"]
            if row["phase"] != "decode" or name not in relevant:
                continue
            token = int(row["token"])
            context = plan["input_length"]+token
            identity = (token, int(row["layer"]), name)
            if name.endswith(".input"):
                kind = "k" if name == "as.input" else "v"
                work = model.input(layouts[kind], 64 if kind == "k" else context)
            else:
                kind = name[3]
                key = (kind, context-1)
                work, coordinates = model.update(layouts[kind], context-1, values,
                                                  kind, word_cache.get(key))
                word_cache[key] = coordinates
            entries = dict(old=int(row["duration_ticks"]), software=matching[identity],
                           direct=work["ticks"])
            count += 1
            for key, value in entries.items():
                totals[key] += value
                by_kernel[name][key] += value
        if count != len(matching):
            raise ValueError("Different algorithm work and placements")
        total = read(case/"result.json")["timing"]["simulated_ticks"]
        setup = read(case/"result.json")["initialization_ticks"]
        direct_decode = total-totals["old"]+totals["direct"]
        cases.append(dict(lanes=lanes, local_bytes_per_cycle=local, operations=count,
                          ticks=totals, by_kernel=by_kernel,
                          original_decode_ms=total/hw.tick_hz*1000,
                          direct_projected_decode_ms=direct_decode/hw.tick_hz*1000,
                          software_decode_ms=read(baseline/"result.json")["timing"]["simulated_seconds"]*1000,
                          modeled_software_preparation_ms=totals["software"]/hw.tick_hz*1000,
                          direct_projected_preparation_ms=totals["direct"]/hw.tick_hz*1000,
                          original_total_initialization_ms=setup/hw.tick_hz*1000))
    sources = (case/"operators.csv", baseline/"operators.csv", source/"plan.json",
               case/"result.json", baseline/"result.json")
    report = dict(
        status="completed", purpose="Explain the throughput and staging bottleneck",
        scope="Analytical resource sensitivity on the same B8 pressure-point placement and word count",
        no_runtime_or_RTL_validation_for_pipeline=True,
        direct_path_assumption="One-pass word assembly and overlapped local producer/consumer stages with charged fill, drain, descriptors and source read. Link, PIM service, merge and reduction remain measured/modelled as in the input traces.",
        fixed_property_case=cases[0],
        bandwidth_router_sensitivity=cases,
        notices=["Overlap is an engineering assumption, not an observed runtime optimization.",
                 "Changing local port throughput or lane count is a hardware design sensitivity.",
                 "End-to-end projections keep initialization and mapping cost from the actual campaign."],
        source_sha256={str(path):sha(path) for path in sources},
    )
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps([dict(lanes=c["lanes"], local=c["local_bytes_per_cycle"],
                          decode_ms=c["direct_projected_decode_ms"],
                          software_ms=c["software_decode_ms"]) for c in cases]))


if __name__ == "__main__":
    main()
