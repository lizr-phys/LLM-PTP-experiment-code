"""Tick-accounted interface to the standalone pinned PIM study backend."""

import ctypes as c
from math import ceil
from pathlib import Path

import numpy as np


_POINTER = c.c_void_p
_SIZE = c.c_size_t
_UINT = c.c_uint
_U64 = c.c_uint64
_STRING = c.c_char_p

_SIGNATURES = {
    "paise_error": (_STRING, []),
    "paise_create": (c.c_int, [c.POINTER(_POINTER), _STRING, _STRING, _UINT, _UINT, c.c_double]),
    "paise_close": (None, [_POINTER]),
    "paise_idle": (c.c_int, [_POINTER, _U64]),
    "paise_load": (c.c_int, [_POINTER, _STRING, _UINT, _UINT, _POINTER, _SIZE, _POINTER]),
    "paise_update": (c.c_int, [_POINTER, _STRING, _POINTER, _POINTER, _SIZE,
                              _POINTER, _SIZE, c.c_int, _U64, _POINTER]),
    "paise_query": (c.c_int, [_POINTER, _STRING, _POINTER, _SIZE, _POINTER, _POINTER, _POINTER,
                             c.c_int, _SIZE, _POINTER, _SIZE, _POINTER, _SIZE, _POINTER]),
}


_REMAP_SIGNATURES = {
    "paise_bank_reset": (None, [_POINTER]),
    "paise_bank_read": (None, [_POINTER, _POINTER]),
    "paise_copy_words": (c.c_int, [_POINTER, _STRING, _POINTER, _POINTER, _SIZE, _POINTER]),
    "paise_clear_words": (c.c_int, [_POINTER, _STRING, _POINTER, _SIZE, _POINTER]),
    "paise_read_words": (c.c_int, [_POINTER, _STRING, _POINTER, _SIZE, _POINTER, _POINTER]),
}


def half_bits(array):
    array = np.asarray(array)
    if array.dtype == np.float16:
        array = array.view(np.uint16)
    return np.ascontiguousarray(array, dtype=np.uint16)


class StudyBackend:
    """Keep device cycles in PIMSimulator and GPU intervals in architectural ticks."""

    def __init__(self, hw, root, library=None):
        self.hw = hw
        self.tick = 0
        self.cycle_ticks = hw.pim["cycle_ticks"]
        self.last_native_cycle = 0
        self._handle = _POINTER()
        self.library = None
        self.compact_updates = False
        self.backend_version = 1
        if library is not None:
            self.library = c.CDLL(str(Path(library).resolve()))
            for name, (result, args) in _SIGNATURES.items():
                func = getattr(self.library, name)
                func.restype = result
                func.argtypes = args
            version = getattr(self.library, "paise_backend_version", None)
            if version is not None:
                version.argtypes = []
                version.restype = _UINT
                self.backend_version = int(version())
            if self.backend_version >= 3:
                for name, (result, args) in _REMAP_SIGNATURES.items():
                    func = getattr(self.library, name)
                    func.restype = result
                    func.argtypes = args
            cfg = hw.pim
            rc = self.library.paise_create(
                c.byref(self._handle), str(root / cfg["device_ini"]).encode(),
                str(root / cfg["system_ini"]).encode(), cfg["channels"], cfg["memory_mib"],
                hw.gpu["gpu_pim_bandwidth_GBs"] * hw.pim_cycle_ns,
            )
            self._check(rc)

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.library.paise_error().decode())

    def close(self):
        if self._handle:
            self.library.paise_close(self._handle)
            self._handle = _POINTER()

    def now(self):
        return self.tick

    def elapse(self, ticks):
        ticks = int(ticks)
        if ticks < 0:
            raise ValueError("Cannot advance by negative ticks")
        self.tick += ticks

    def _synchronize(self):
        if not self._handle:
            raise RuntimeError("Native PIM was not enabled")
        target = (self.tick + self.cycle_ticks - 1) // self.cycle_ticks
        if target > self.last_native_cycle:
            self._check(self.library.paise_idle(self._handle, target - self.last_native_cycle))
            self.last_native_cycle = target
        self.tick = self.last_native_cycle * self.cycle_ticks

    def _record_native(self, cycles):
        self.tick += int(cycles) * self.cycle_ticks
        self.last_native_cycle += int(cycles)

    def load(self, name, layout):
        data = half_bits(layout.image)
        receipt = np.zeros(7, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_load(
            self._handle, name.encode(), layout.physical_rows, layout.physical_cols,
            data.ctypes.data, data.size, receipt.ctypes.data,
        ))
        self._record_native(receipt[0])
        return receipt[1:].tolist()

    def update(self, name, words, masks, values, merge_ticks=0):
        words = np.ascontiguousarray(words, dtype=np.uint64)
        masks = np.ascontiguousarray(masks, dtype=np.uint16)
        payload = half_bits(values)
        if words.size != masks.size or payload.size != masks.size * 16:
            raise ValueError("Wrong masked KV update shape")
        if self.compact_updates:
            selected = masks[:, None] & (1 << np.arange(16, dtype=np.uint16))
            payload = payload.reshape(-1, 16)[selected != 0]
        receipt = np.zeros(7, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_update(
            self._handle, name.encode(), words.ctypes.data, masks.ctypes.data, masks.size,
            payload.ctypes.data, payload.size, int(self.compact_updates),
            ceil(merge_ticks / self.cycle_ticks), receipt.ctypes.data,
        ))
        self._record_native(receipt[0])
        return receipt[1:].tolist()

    def query(self, name, inputs, timing, templates, work, physical_rows, selected=None, gated=False):
        if int(gated) >= 2 and self.backend_version < 2:
            raise ValueError("The selected shared library lacks template forwarding")
        packed = half_bits(inputs)
        timings = np.ascontiguousarray(timing, dtype=np.uint64)
        positions = np.ascontiguousarray(templates, dtype=np.uint32)
        lane_work = np.ascontiguousarray(work, dtype=np.uint8)
        rows = np.empty(0, dtype=np.uint32) if selected is None else selected
        if positions.size != packed.size // 16 or lane_work.size != positions.size or timings.size != 7:
            raise ValueError("Query payload and timing metadata do not agree")
        if selected is not None and (selected.dtype != np.uint32 or not selected.flags.c_contiguous):
            raise ValueError("Selection must be a contiguous uint32 array")
        output = np.empty((rows.size if rows.size else physical_rows) * 16, dtype=np.uint16)
        receipt = np.zeros(9, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_query(
            self._handle, name.encode(), packed.ctypes.data, packed.size, positions.ctypes.data,
            lane_work.ctypes.data, timings.ctypes.data, int(gated), physical_rows, rows.ctypes.data,
            rows.size, output.ctypes.data, output.size, receipt.ctypes.data,
        ))
        self._record_native(receipt[0])
        return output, receipt.tolist()

    def reset_bank_counts(self):
        if self.backend_version < 3:
            raise ValueError("The shared library lacks native bank receipts")
        self.library.paise_bank_reset(self._handle)

    def bank_counts(self):
        counts = np.zeros((64,16,4), dtype=np.uint64)
        self.library.paise_bank_read(self._handle, counts.ctypes.data)
        return counts

    def copy_words(self, name, source, target):
        source = np.ascontiguousarray(source, dtype=np.uint64)
        target = np.ascontiguousarray(target, dtype=np.uint64)
        if not source.size or source.shape != target.shape:
            raise ValueError("The native copy spans do not match")
        receipt = np.zeros(2, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_copy_words(
            self._handle, name.encode(), source.ctypes.data, target.ctypes.data,
            source.size, receipt.ctypes.data))
        self._record_native(int(receipt[0]) + int(receipt[1]))
        return receipt.tolist()

    def clear_words(self, name, words):
        words = np.ascontiguousarray(words, dtype=np.uint64)
        if not words.size:
            raise ValueError("An empty native clear is not a C data operation")
        receipt = np.zeros(1, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_clear_words(
            self._handle, name.encode(), words.ctypes.data, words.size, receipt.ctypes.data))
        self._record_native(receipt[0])
        return int(receipt[0])

    def read_words(self, name, words):
        words = np.ascontiguousarray(words, dtype=np.uint64)
        data = np.empty((words.size,16), dtype=np.uint16)
        receipt = np.zeros(1, dtype=np.uint64)
        self._synchronize()
        self._check(self.library.paise_read_words(
            self._handle, name.encode(), words.ctypes.data, words.size, data.ctypes.data,
            receipt.ctypes.data))
        self._record_native(receipt[0])
        return data
