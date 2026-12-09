"""Single-pass ATU preparation with bounded staging and query broadcast."""
import math
import numpy as np

from .ablation_pilot import AtuIngress
from .hardware import Cost
from .layout import ColumnSequentialLayout


def streamed_input(layout, queries, active_cols):
    """Make the exact packed PIM input. Broadcast a template for each K group."""
    if queries.shape != (layout.matrices, active_cols):
        raise ValueError("Query shape disagrees with active columns")
    packed = np.empty((layout.physical_rows // 64, layout.physical_cols), np.float16)
    if isinstance(layout, ColumnSequentialLayout):
        for block in range(layout.column_blocks):
            start = block * 256
            width = min(256, max(0, active_cols - start))
            first = (np.arange(layout.matrices) * layout.column_blocks + block)
            for slot in range(layout.channels_per_group):
                target = first * layout.channels_per_group + slot
                if width:
                    packed[target, :width] = queries[:, start:start + width]
                packed[target, width:] = 0
        packed[layout.matrices * layout.column_blocks * layout.channels_per_group:] = 0
    else:
        count = layout.channels_per_group
        lanes = np.arange(layout.physical_cols)
        within_group = (lanes % 16) // layout.fragment
        column = lanes // 16 * layout.fragment + lanes % layout.fragment
        for group in range(layout.groups):
            template = np.empty(layout.physical_cols, np.float16)
            head = group * layout.group + within_group
            valid = (head < layout.matrices) & (column < active_cols)
            template[valid] = queries[head[valid], column[valid]]
            template[~valid] = 0
            packed[group * count:(group + 1) * count] = template
        packed[layout.groups * count:] = 0
    return packed


class StreamedAtuIngress(AtuIngress):
    """Price source read, lane routes, staging writes/reads and lookup serially.

    The stream is split at the configured staging capacity. Every final input
    word is emitted, including padding. A repeated K query is read from its
    interleaved template for each destination rather than routed again.
    """

    def stream_cost(self, source_bytes, lanes, staged_bytes, emitted_bytes,
                    metadata_bytes, lookups):
        p = self.p
        local_bytes = staged_bytes + emitted_bytes + metadata_bytes
        chunks = math.ceil(max(staged_bytes, emitted_bytes) /
                           p["streaming_buffer_bytes"])
        lanes += math.ceil(staged_bytes / 32) + math.ceil(emitted_bytes / 32)
        # A single descriptor covers one bounded block. The final output is
        # consumed by the existing MAC upload or complete-word write path.
        cycles = (
            math.ceil(lookups / p["lookup_ports"]) * p["lookup_latency_cycles"]
            + math.ceil(lanes / p["routed_fp16_lanes_per_cycle"])
            + math.ceil(local_bytes / p["local_buffer_bytes_per_cycle"])
            + chunks * self.hw.gpu["descriptor_words"]
            * self.hw.gpu["descriptor_word_cycles"]
        )
        reads = math.ceil(source_bytes * self.hw.tick_hz /
                          (self.hw.gpu["memory_bandwidth_GBs"] * 1e9))
        compute = cycles * self.cycle_ticks
        ticks = compute + reads
        self.work.update(source_read_bytes=source_bytes, routed_fp16_lanes=lanes,
                         staged_bytes=staged_bytes, emitted_bytes=emitted_bytes,
                         local_buffer_bytes=local_bytes, lookup_count=lookups,
                         bounded_blocks=chunks, modeled_ticks=ticks)
        return Cost(source_bytes, staged_bytes + metadata_bytes, lanes, compute,
                    reads, 0, ticks, ticks)

    def input_cost(self, layout, active_cols):
        final_bytes = layout.physical_rows // 64 * layout.physical_cols * 2
        source_lanes = layout.matrices * active_cols
        if isinstance(layout, ColumnSequentialLayout):
            staged = final_bytes // layout.channels_per_group
        else:
            # Keep each repeated 32B template word in the local stream until
            # its channel destinations have consumed the required copies.
            staged = layout.groups * layout.physical_cols * 2
            # A zero template is also needed for padding channel slots.
            if layout.groups * layout.channels_per_group < layout.physical_rows // 64:
                staged = max(staged, 32)
        return self.stream_cost(
            source_lanes * 2, source_lanes, staged, final_bytes, 0,
            math.ceil(final_bytes / self.p["management_granularity_bytes"]),
        )

    def update_cost(self, layout, words, values):
        word_bytes = len(words) * 32
        grain_words = self.p["management_granularity_bytes"] // 32
        lookups = len({int(word) // grain_words for word in words})
        # A complete masked-update payload is staged and consumed once. Old
        # lanes come from the separately timed physical read and merge.
        return self.stream_cost(values.nbytes, values.size, word_bytes, word_bytes,
                                len(words) * 10, lookups)
