"""Functional FP16 lane routing and explicit 32-byte memory transactions.

The recipe uses the EXISTING PAISE layout. It is not a new M3 layout, and is
separate from the configurable SRAM management-granule translation.
"""
from dataclasses import dataclass
from types import MappingProxyType
import struct
import numpy as np
from .layout import Layout, ColumnSequentialLayout
from .ptp_resources import integer

WORD_BYTES = 32
LANES = 16


def pim_word_address(word, lane, physical_cols, channels, base_row):
    """Diagnostic TensorBackend::address / Fig13 encoder, not a live PIM request.

    All geometry is explicit. A frame relocation still needs an external MAC
    geometry/allocator validator before it may be used with the real backend.
    """
    from .paper import aquabolt_address
    word = integer(word, "physical packed word")
    lane = integer(lane, "FP16 lane")
    physical_cols = integer(physical_cols, "physical_cols", 256)
    channels = integer(channels, "channels", 1)
    base_row = integer(base_row, "base_row")
    if lane >= LANES or physical_cols % 256 or channels > 64 or channels & (channels-1):
        raise ValueError("unsupported lane/column/channel geometry")
    if base_row % 2:
        raise ValueError("TensorBackend matrices require an even base row")
    rr, cc = divmod(word, physical_cols // LANES)
    tile, local = divmod(rr, channels * 64)
    channel, local = divmod(local, 64)
    pu, grfb = divmod(local, 8)
    iteration = cc // 8
    column = tile*(physical_cols//256)*64 + (iteration//2)*64 + grfb*8 + cc%8
    fields = dict(channel=channel, rank=0,
                  bank=(pu//2)*4+(pu%2)*2+iteration%2,
                  row=base_row+column//32, column=column%32)
    address = aquabolt_address(**fields, offset=lane*2)
    return dict(**fields, byte_offset=lane*2, address=address)


class MappingFault(ValueError):
    pass


class UninitializedRead(MappingFault):
    pass


@dataclass(frozen=True)
class TableEntry:
    physical_grain: int
    kind: str = "kv"
    valid: bool = True

    def __post_init__(self):
        object.__setattr__(self, "physical_grain",
                           integer(self.physical_grain, "physical_grain"))
        if not isinstance(self.kind, str) or not self.kind or not isinstance(self.valid, bool):
            raise ValueError("entry kind and boolean Valid are required")


@dataclass(frozen=True)
class GrainTable:
    granularity_bytes: int
    entries: object
    generation: int = 0

    def __post_init__(self):
        size = integer(self.granularity_bytes, "granularity_bytes", WORD_BYTES)
        if size % WORD_BYTES:
            raise ValueError("management granularity must contain complete 32B words")
        generation = integer(self.generation, "generation")
        entries = dict(self.entries)
        if not entries:
            raise ValueError("empty mapping table")
        for key, entry in entries.items():
            integer(key, "logical_grain")
            if not isinstance(entry, TableEntry):
                raise TypeError("TableEntry required")
        if len({e.physical_grain for e in entries.values()}) != len(entries):
            raise MappingFault("aliased physical grains are unsupported")
        object.__setattr__(self, "granularity_bytes", size)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "entries", MappingProxyType(entries))

    @property
    def words_per_grain(self):
        return self.granularity_bytes // WORD_BYTES

    def resolve(self, packed_word):
        packed_word = integer(packed_word, "packed_word")
        grain, offset = divmod(packed_word, self.words_per_grain)
        entry = self.entries.get(grain)
        if entry is None or not entry.valid:
            raise MappingFault(f"unmapped/invalid packed grain {grain}")
        return entry.physical_grain * self.words_per_grain + offset


class WordStore:
    """Small functional memory, with no implicit zero-filled or free read path.

    This store has no PIM MACs, DRAM timing, channel arbitration or hardware clock.
    """
    def __init__(self, capacity_words, ledger):
        self.capacity_words = integer(capacity_words, "capacity_words", 1)
        self.ledger = ledger
        self._words = {}

    def check(self, word):
        word = integer(word, "physical_word")
        if word >= self.capacity_words:
            raise MappingFault("physical word exceeds the fixed memory budget")
        return word

    def require_initialized(self, word):
        word = self.check(word)
        if word not in self._words:
            raise UninitializedRead(f"word {word} has not been initialized")
        return word

    def inspect(self, word):
        """Unmetered diagnostic inspection; never used to perform a data request."""
        return self._words[self.require_initialized(word)]

    def read(self, word, operation, resource="pim_read_bytes"):
        data = self.inspect(word)
        self.ledger.record(operation, resource, WORD_BYTES)
        return data

    def write(self, word, data, operation, resource="pim_write_bytes"):
        word = self.check(word)
        data = bytes(data)
        if len(data) != WORD_BYTES:
            raise ValueError("a physical write must contain exactly 32 bytes")
        self._words[word] = data
        self.ledger.record(operation, resource, WORD_BYTES)

    def initialize(self, table, image):
        """Store all packed bytes, INCLUDING zero padding, with metered writes."""
        image = bytes(image)
        if len(image) % WORD_BYTES:
            raise ValueError("packed image must contain complete words")
        count = len(image) // WORD_BYTES
        padded_count = len(table.entries) * table.words_per_grain
        if set(table.entries) != set(range(len(table.entries))) or count > padded_count:
            raise ValueError("initial image requires a dense logical packed range")
        for word in range(padded_count):
            start = word * WORD_BYTES
            data = image[start:start+WORD_BYTES] if word < count else bytes(WORD_BYTES)
            self.write(table.resolve(word), data, "initialization")


class LayoutRouter:
    """Canonical FP16 element -> (packed word, lane), before SRAM relocation.

    Calling these Python index functions is functional emulation. Its routing
    work is logged, not assumed to be a free feature of a coarse SRAM entry.
    """
    def __init__(self, layout):
        if not isinstance(layout, Layout):
            raise TypeError("an existing PAISE Layout is required")
        if min(layout.matrices, layout.rows, layout.cols) <= 0:
            raise ValueError("positive tensor shape required")
        self.layout = layout
        self.elements = layout.matrices * layout.rows * layout.cols

    def route(self, element):
        element = integer(element, "logical FP16 element")
        if element >= self.elements:
            raise MappingFault("logical element outside this tensor")
        layout = self.layout
        matrix, rest = divmod(element, layout.rows * layout.cols)
        row, col = divmod(rest, layout.cols)
        if isinstance(layout, ColumnSequentialLayout):
            physical_row = int(layout.block_rows(matrix, col // 256, row))
            physical_col = col % 256
        else:
            physical_row = int(layout.row_index(matrix, row))
            physical_col = int(layout.col_index(matrix, col))
        if not (0 <= physical_row < layout.physical_rows and
                0 <= physical_col < layout.physical_cols):
            raise MappingFault("layout recipe produced an out-of-image address")
        scalar = physical_row * layout.physical_cols + physical_col
        return divmod(scalar, LANES)


class AddressTranslator:
    """A request-level prototype; it does not replace PaiseExecutor DLA kernels."""
    def __init__(self, router, fabric):
        self.router = router
        self.fabric = fabric
        self.ledger = fabric.ledger

    def write_lanes(self, items):
        patches = {}
        seen = set()
        count = 0
        for element, bits in items:
            bits = integer(bits, "FP16 payload bits")
            if bits > 65535:
                raise ValueError("FP16 payload must fit 16 bits")
            word, lane = self.router.route(element)
            if (word, lane) in seen:
                raise ValueError("duplicate logical/physical lane in one request")
            seen.add((word, lane))
            mask, payload = patches.setdefault(word, [0, bytearray(WORD_BYTES)])
            patches[word][0] = mask | (1 << lane)
            struct.pack_into("<H", payload, lane * 2, bits)
            count += 1
        if not count:
            return
        with self.fabric.request() as lease:
            self.ledger.record("write.source", "gpu_source_read_bytes", count * 2)
            self.ledger.record("write.route", "fp16_lane_routes", count)
            self.fabric.write_many(lease, patches)

    def read_lanes(self, elements):
        routes = [self.router.route(element) for element in elements]
        if not routes:
            return []
        with self.fabric.request() as lease:
            self.ledger.record("read.route", "fp16_lane_routes", len(routes))
            words = self.fabric.read_many(lease, [word for word, _ in routes])
            result = [struct.unpack_from("<H", words[word], lane * 2)[0]
                      for word, lane in routes]
            self.ledger.record("read.result", "gpu_result_write_bytes", len(result) * 2)
            return result

    def _range(self, byte_offset, length):
        byte_offset = integer(byte_offset, "byte_offset")
        length = integer(length, "length")
        if byte_offset % 2 or length % 2:
            raise ValueError("this prototype accepts aligned FP16 requests")
        if byte_offset + length > self.router.elements * 2:
            raise MappingFault("request crosses the logical tensor end")
        return range(byte_offset // 2, (byte_offset + length) // 2)

    def write(self, byte_offset, data):
        data = bytes(data)
        elements = self._range(byte_offset, len(data))
        bits = struct.unpack("<" + "H" * len(elements), data)
        self.write_lanes(zip(elements, bits))

    def read(self, byte_offset, length):
        bits = self.read_lanes(self._range(byte_offset, length))
        return struct.pack("<" + "H" * len(bits), *bits)

    def kv_update(self, kind, position, values):
        """Update K's row or transposed V's column without overwriting old lanes."""
        values = np.asarray(values)
        if values.dtype != np.dtype(np.float16):
            raise TypeError("KV payload must already use the existing FP16 storage precision")
        layout = self.router.layout
        position = integer(position, "KV position")
        if kind == "k":
            if position >= layout.rows or values.shape != (layout.matrices, layout.cols):
                raise ValueError("K update shape/position mismatch")
            coordinates = ((m * layout.rows + position) * layout.cols + col
                           for m in range(layout.matrices) for col in range(layout.cols))
        elif kind == "v":
            if position >= layout.cols or values.shape != (layout.matrices, layout.rows):
                raise ValueError("V update shape/position mismatch")
            coordinates = ((m * layout.rows + row) * layout.cols + position
                           for m in range(layout.matrices) for row in range(layout.rows))
        else:
            raise ValueError("KV kind must be k or v")
        bits = np.ascontiguousarray(values).view(np.uint16).ravel()
        self.write_lanes(zip(coordinates, (int(x) for x in bits)))

