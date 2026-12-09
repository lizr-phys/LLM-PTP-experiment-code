"""Native PIM decode with a modeled, bounded ATU request pipeline."""
import math

import numpy as np

from .atu_streaming import streamed_input
from .experiment import PaiseExecutor
from .hardware import Cost


class AtuRequestPipeline:
    """Prepare ready-to-issue words without a second packed staging array.

    The ATU model ends when a word is ready. Gem5Backend retains native input
    uploads, PIM commands, result reads, and the physical KV RMW transactions.
    Source reads and descriptors are charged separately. Independent local
    stages overlap within a bounded burst window.
    """

    def __init__(self, hardware, parameters):
        self.hw = hardware
        self.params = parameters
        self.word_bytes = hardware.pim["burst_bytes"]
        self.cycle_ticks, remainder = divmod(hardware.tick_hz, hardware.gpu_hz)
        if remainder:
            raise ValueError("ATU model requires an integer tick per front-end cycle")
        for field in ("word_queue_depth", "grain_bytes", "entry_bytes",
                      "lookup_ports", "lookup_latency_cycles",
                      "fp16_lanes_per_cycle", "local_bytes_per_cycle"):
            if type(parameters[field]) is not int or parameters[field] <= 0:
                raise ValueError(f"ATU {field} must be a positive integer")
        if parameters["grain_bytes"] % self.word_bytes:
            raise ValueError("Mapping grain must contain whole PIM words")

    def prepare(self, source_bytes, lanes, payload_bytes, metadata_bytes, lookups):
        p = self.params
        words, tail = divmod(payload_bytes, self.word_bytes)
        if not words or tail:
            raise ValueError("The PIM payload must contain complete words")
        local_bytes = payload_bytes + metadata_bytes
        blocks = math.ceil(words / p["word_queue_depth"])
        lookup = math.ceil(lookups / p["lookup_ports"])
        routing = math.ceil(lanes / p["fp16_lanes_per_cycle"])
        issue = math.ceil(local_bytes / p["local_bytes_per_cycle"])
        fill_and_drain = blocks * (p["lookup_latency_cycles"] + 2)
        pipeline_ticks = (max(lookup, routing, issue) + fill_and_drain) * self.cycle_ticks
        source_ticks = math.ceil(
            source_bytes * self.hw.tick_hz /
            (self.hw.gpu["memory_bandwidth_GBs"] * 10**9)
        )
        command_ticks = (self.hw.gpu["descriptor_words"] *
                         self.hw.gpu["descriptor_word_cycles"] * self.cycle_ticks)
        total = source_ticks + pipeline_ticks + command_ticks
        return Cost(source_bytes, local_bytes, lanes, pipeline_ticks, source_ticks,
                    command_ticks, total, total)

    def input_cost(self, layout, active_cols):
        lanes = layout.matrices * active_cols
        output_bytes = layout.physical_rows // 64 * layout.physical_cols * 2
        # Payload bypasses address lookup. The command resolves the resident
        # target once; all payload words still use lane assembly and issue.
        return self.prepare(2 * lanes, lanes, output_bytes, 0, 1)

    def update_cost(self, words, values):
        words_per_grain = self.params["grain_bytes"] // self.word_bytes
        # The static native layout groups a command's word addresses by grain.
        # One resolved base is reused within that command. Every word is issued,
        # including its 8-byte address and 2-byte lane mask.
        grains = {int(word) // words_per_grain for word in words}
        return self.prepare(values.nbytes, values.size, len(words) * self.word_bytes,
                            len(words) * 10, len(grains))

    def install_cost(self, layouts):
        entries = sum(math.ceil(layout.physical_bytes / self.params["grain_bytes"])
                      for layout in layouts)
        size = entries * self.params["entry_bytes"]
        # Table population uses an entry write port and local SRAM bandwidth.
        cycles = max(entries, math.ceil(size / self.params["local_bytes_per_cycle"]))
        ticks = cycles * self.cycle_ticks
        return Cost(0, size, entries, ticks, 0, 0, ticks, ticks)


class NativeAtuExecutor(PaiseExecutor):
    """Keep the fixed AS/AV route while replacing only decode preparation."""

    def __init__(self, *args, atu_parameters, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode != "paise" or self.offload_policy != "as_av" or self.hw.dla_model is None:
            raise ValueError("The native ATU contrast requires fixed AS/AV and trace DLA")
        self.atu = AtuRequestPipeline(self.hw, atu_parameters)

    def initialize(self, model, cache):
        # Both fixed arms use the same physical prefill pack and resident load.
        super().initialize(model, cache)
        cost = self.atu.install_cost(self.layouts.values())
        self.stats.gpu("atu.table_install", "atu_setup", -1, cost)

    def dla_inputs(self, layout, queries, active_cols=None):
        if self.phase != "decode":
            return super().dla_inputs(layout, queries, active_cols)
        active = layout.cols if active_cols is None else active_cols
        packed = streamed_input(layout, queries[:, :active], active)
        if not np.array_equal(packed.view(np.uint16), layout.inputs(queries).view(np.uint16)):
            raise ValueError("ATU changed the packed native input")
        return packed

    def transform_cost(self, name, layer, layout, source_bytes, kind,
                       active_rows=None, bias_bytes=0):
        if self.phase == "decode" and name in ("as.input", "av.input"):
            active_cols = source_bytes // (layout.matrices * 2)
            self.stats.gpu(name, "atu", layer, self.atu.input_cost(layout, active_cols))
        else:
            super().transform_cost(name, layer, layout, source_bytes, kind,
                                   active_rows, bias_bytes)

    def dla_update(self, layout, position, values, kind):
        if self.phase != "decode":
            return super().dla_update(layout, position, values, kind)
        update = layout.k_update if kind == "k" else layout.v_update
        words, masks, payload = update(position, values)
        preparation = self.atu.update_cost(words, values)
        merge = self.hw.trace_cost(self.hw.dla_model.merge(masks))
        return words, masks, payload, preparation, merge

    def kv_update(self, layer, k, v, start, cache):
        first = len(self.stats.events)
        super().kv_update(layer, k, v, start, cache)
        for event in self.stats.events[first:]:
            if event["name"] in ("kv.k.index", "kv.v.index"):
                event["category"] = "atu"
