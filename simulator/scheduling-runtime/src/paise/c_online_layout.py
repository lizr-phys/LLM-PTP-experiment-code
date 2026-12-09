"""Bank-aware V-slot relabeling for the authorized C comparison."""

from collections import defaultdict

import numpy as np

from .atu_streaming import streamed_input
from .layout import ColumnSequentialLayout


class SwappedVLayout(ColumnSequentialLayout):
    """Swap complete physical 64-row slots, preserving their FP16 lane order."""

    def __init__(self, original, swaps):
        super().__init__(original.matrices, original.rows, original.cols,
                         original.channels, original.group)
        if self.rows != 64:
            raise ValueError("The C workload needs one 64-row slot per head and token block")
        self.slots = np.arange(self.matrices * self.column_blocks, dtype=np.int64)
        used = set()
        for src, dst in swaps:
            if not (0 <= src < self.slots.size and 0 <= dst < self.slots.size
                    and src != dst and src not in used and dst not in used):
                raise ValueError("Duplicate or unallocated C slot")
            self.slots[src], self.slots[dst] = self.slots[dst], self.slots[src]
            used.update((src, dst))
        self.slots = self.slots.reshape(self.matrices, self.column_blocks)

    def block_rows(self, matrix, block, rows):
        return self.slots[matrix, block] * 64 + rows

    def inputs(self, queries):
        return streamed_input(self, queries, self.cols)


def balance_observed_channels(layout, block, idle_block, native_bank_counts):
    """Split the warmed V update slots across the source and idle channels.

    Only foreground native update receipts from the training prefix enter the
    ranking. Pair a head's active block with the same head's idle future block.
    """
    if not 0 <= block < idle_block < layout.column_blocks or layout.rows != 64:
        raise ValueError("Invalid active or idle V block")
    counts = np.asarray(native_bank_counts)
    if counts.ndim != 4 or counts.shape[1:] != (layout.channels, 16, 4):
        raise ValueError("Malformed per-bank training receipt")
    writes = counts[..., 1].sum(axis=(0, 2))
    conflicts = counts[..., 3].sum(axis=(0, 2))
    sources = defaultdict(list)
    for head in range(layout.matrices):
        src = layout.block_rows(head, block, 0) // 64
        dst = layout.block_rows(head, idle_block, 0) // 64
        channel = int(src % layout.channels)
        other = int(dst % layout.channels)
        if writes[channel] and not writes[other]:
            sources[channel].append((int(src), int(dst)))
    if not sources:
        raise ValueError("Training window did not observe a useful idle destination")
    order = sorted(sources, key=lambda ch: (-int(conflicts[ch]), -int(writes[ch]), ch))
    swaps = [pair for ch in order for pair in sorted(sources[ch])[:len(sources[ch])//2]]
    if not swaps:
        raise ValueError("Each selected busy channel must have several native V slots")
    return swaps, dict(training_writes_by_channel=writes.tolist(),
                       training_conflicts_by_channel=conflicts.tolist(),
                       ranked_channels=order)


def live_slot_words(swaps, first_word, word_count):
    """Return the exact packed words to copy, using a fixed 32B payload."""
    if not 0 <= first_word <= 16-word_count or word_count <= 0:
        raise ValueError("Invalid V slot word range")
    source, target = [], []
    for left, right in swaps:
        for row in range(64):
            for column in range(first_word, first_word+word_count):
                source.append((left*64+row)*16+column)
                target.append((right*64+row)*16+column)
    return np.asarray(source, dtype=np.uint64), np.asarray(target, dtype=np.uint64)
