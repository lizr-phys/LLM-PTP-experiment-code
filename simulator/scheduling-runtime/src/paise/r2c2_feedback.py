"""R2C2 diagnostic EMA only; does not replace the production StaticScheduler."""
from collections import deque
import math

class EMAFeedback:
    """Normalize each completed task before the sliding average, then apply EMA."""
    def __init__(self, smoothing, window=1, initial=1.0):
        if not 0 < smoothing < 1 or window < 1 or int(window) != window:
            raise ValueError("invalid EMA parameters")
        if not math.isfinite(initial) or initial <= 0:
            raise ValueError("invalid initial coefficient")
        self.smoothing = float(smoothing)
        self.ratios = deque(maxlen=int(window))
        self.eta = float(initial)
        self.updates = 0
        self.observations = 0

    def observe(self, actual, predicted):
        if not all(math.isfinite(v) and v > 0 for v in (actual, predicted)):
            raise ValueError("latencies must be finite and positive")
        self.observations += 1
        self.ratios.append(actual / predicted)
        if len(self.ratios) == self.ratios.maxlen:
            average = sum(self.ratios) / len(self.ratios)
            self.eta = self.smoothing*self.eta + (1-self.smoothing)*average
            self.updates += 1
        return self.eta

def ideal_updates(smoothing, target, absolute_tolerance):
    error = abs(1.0-target)
    if error <= absolute_tolerance:
        return 0
    return max(0, math.ceil(math.log(absolute_tolerance/error)/math.log(smoothing)))

def stable_span(rows, target, tolerance, hold=8):
    """First qualifying run and its confirmation; no missing run is converted to zero."""
    run = []
    for row in rows:
        if row["update"] > 0 and abs(row["eta"]-target) <= tolerance:
            run.append(row)
            if len(run) == hold:
                return {"first_update": run[0]["update"],
                        "first_observation": run[0]["observation"],
                        "confirmed_update": row["update"],
                        "confirmed_observation": row["observation"]}
        else:
            run = []
    return {"first_update": None, "first_observation": None,
            "confirmed_update": None, "confirmed_observation": None}
