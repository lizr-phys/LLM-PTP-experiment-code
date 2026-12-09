"""Active attention result words and compact FP32-to-FP16 reduction.

The plan controls result reads; the resident KV geometry and full native MAC
remain independent of the plan. Result word indices follow PIMKernel::readResult.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np

from .layout import ColumnSequentialLayout


@dataclass(frozen=True)
class AttentionOutput:
    layout: object
    context: int
    rows: np.ndarray
    blocks: int
    logical_order: np.ndarray | None = None

    @classmethod
    def from_layout(cls, layout, context):
        values = isinstance(layout, ColumnSequentialLayout)
        capacity = layout.cols if values else layout.rows
        if not isinstance(context, int) or not 1 <= context <= capacity:
            raise ValueError("Attention context is outside the resident KV capacity")

        if values:
            blocks = ceil(context / 256)
            head = np.arange(layout.matrices, dtype=np.int64)[:, None, None]
            block = np.arange(blocks, dtype=np.int64)[None, :, None]
            dim = np.arange(layout.rows, dtype=np.int64)[None, None, :]
            indices = layout.block_rows(head, block, dim)
        else:
            blocks = 1
            head = np.arange(0, layout.matrices, layout.group, dtype=np.int64)[:, None]
            idx = np.arange(context, dtype=np.int64)[None, :]
            indices = layout.row_index(head, idx)

        indices = indices.ravel()
        order = np.argsort(indices, kind="stable")
        physical = indices[order]
        if physical[-1] >= layout.physical_rows or np.any(np.diff(physical) <= 0):
            raise ValueError("Result selection violates the native word order")
        logical = None if np.array_equal(indices, physical) else np.argsort(order)
        return cls(layout, context, physical.astype(np.uint32), blocks, logical)

    @property
    def bytes(self):
        return self.rows.size * 32

    @property
    def is_value(self):
        return isinstance(self.layout, ColumnSequentialLayout)

    def compact(self, full):
        full = np.asarray(full, dtype=np.uint16)
        if full.size != self.layout.physical_rows * 16:
            raise ValueError("Wrong full native result size")
        return full.reshape(-1, 16)[self.rows]

    def reduce(self, packed, bias=None):
        packed = np.asarray(packed, dtype=np.uint16)
        if packed.size != self.rows.size * 16:
            raise ValueError("Wrong compact native result size")
        partials = packed.view(np.float16).reshape(-1,16)
        if self.logical_order is not None:
            partials = partials[self.logical_order]
        layout = self.layout

        if self.is_value:
            by_block = partials.reshape(layout.matrices, self.blocks, layout.rows, 16)
            result = np.zeros((layout.matrices, layout.rows), dtype=np.float32)
            for block in range(self.blocks):
                result += by_block[:, block].sum(axis=-1, dtype=np.float32)
        else:
            by_head = partials.reshape(-1, self.context, layout.group, layout.fragment)
            result = by_head.sum(axis=-1, dtype=np.float32).transpose(0, 2, 1)
            result = result.reshape(-1, self.context)[:layout.matrices]
        if bias is not None:
            result += np.asarray(bias,dtype=np.float32)
        return result.astype(np.float16)

    def cost(self, hw, bias=None):
        """Use the same architectural resources used for GPU AS/AV.

        Adopt the existing fallback cost convention for layout output:
        two vector instructions per summand and nine index/final-store
        instructions per result. Read all transported words, including padding.
        """
        if self.is_value:
            outputs = self.layout.matrices * self.layout.rows
            terms = self.blocks * 16
        else:
            outputs = self.layout.matrices * self.context
            terms = self.layout.fragment
        reads = self.bytes
        instructions = outputs * (2 * terms + 9)
        if self.logical_order is not None:
            # One compact-index lookup and one selection instruction per
            # physical partial word, charged with the fused reduction reads.
            reads += self.rows.size * 4
            instructions += self.rows.size
        if bias is not None:
            reads += np.asarray(bias).nbytes
            instructions += outputs
        return hw.cost(reads, outputs * 2, instructions, ceil(outputs / 256))
