"""Reuse host FP32 conversions without changing any model or timing operation."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps

import numpy as np

from paise.experiment import PaiseExecutor
from paise.model import FunctionalExecutor


class WeightView:
    def __init__(self, source, converted):
        self.shape = source.shape
        self.dtype = source.dtype
        self._converted = converted

    def astype(self, dtype):
        if np.dtype(dtype) != self._converted.dtype:
            raise ValueError("Unexpected linear weight conversion")
        return self._converted


class LinearConversions:
    """Keep finished conversions for this layer, backed by the original weight arrays."""

    def __init__(self, limit=840_000_000):
        self.limit = limit
        self.views = OrderedDict()
        self.bytes = 0
        self.hit = 0
        self.miss = 0
        self.peak_bytes = 0

    def clear(self):
        self.views.clear()
        self.bytes = 0

    def weight(self, original):
        key = id(original)
        if key in self.views:
            self.views.move_to_end(key)
            self.hit += 1
            return self.views[key][1]
        self.miss += 1
        converted = original.astype(np.float32)
        view = WeightView(original, converted)
        if converted.nbytes <= self.limit:
            while self.bytes + converted.nbytes > self.limit:
                _, (_, _, reserved) = self.views.popitem(last=False)
                self.bytes -= reserved
            self.views[key] = original, view, converted.nbytes
            self.bytes += converted.nbytes
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return view

    def adapt(self, method):
        @wraps(method)
        def cached(executor, name, layer, x, w, bias=None):
            return method(executor, name, layer, x, self.weight(w), bias)
        return cached

    @contextmanager
    def install(self):
        reference = FunctionalExecutor.linear
        simulated = PaiseExecutor.gpu_linear
        FunctionalExecutor.linear = self.adapt(reference)
        PaiseExecutor.gpu_linear = self.adapt(simulated)
        try:
            yield
        finally:
            FunctionalExecutor.linear = reference
            PaiseExecutor.gpu_linear = simulated
            self.clear()

