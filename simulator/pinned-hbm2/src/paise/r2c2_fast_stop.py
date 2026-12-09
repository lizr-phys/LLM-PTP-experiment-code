"""Equivalent past-only EMA stopping with constant-time envelope extrema."""
from collections import deque
import math
from .r2c2_matched import OnlineController


class FastStopState:
    def __init__(self, epsilon, smoothing=.8, window=8, hold=8):
        if epsilon <= 0 or not 0 < smoothing < 1 or window < 1 or hold < 1:
            raise ValueError("invalid stopping parameters")
        self.epsilon=epsilon
        self.smoothing=float(smoothing)
        self.window=window
        self.hold=hold
        self.ratios=deque(maxlen=window)
        self.eta=1.0
        self.observations=0
        self.updates=0
        self.streak=0
        self.bound=None
        self.interval=None
        self.first_confirmation=None
        self.mean_low=None
        self.mean_high=None

    @property
    def feedback(self):
        return self

    def observe(self, actual, predicted):
        if not math.isfinite(actual) or actual <= 0 or not math.isfinite(predicted) or predicted <= 0:
            raise ValueError("latencies must be finite and positive")
        self.observations+=1
        self.ratios.append(actual/predicted)
        if len(self.ratios) < self.window:
            return self.eta
        mean=sum(self.ratios)/self.window
        self.eta=self.smoothing*self.eta+(1-self.smoothing)*mean
        self.updates+=1
        self.mean_low=mean if self.mean_low is None else min(self.mean_low,mean)
        self.mean_high=mean if self.mean_high is None else max(self.mean_high,mean)
        if self.updates < self.window:
            self.streak=0
            return self.eta
        low=self.mean_low
        high=self.mean_high
        span=high-low
        low-=2*span+1/predicted
        high+=2*span+1/predicted
        self.interval=(low,high)
        self.bound=max(abs(self.eta/low-1),abs(self.eta/high-1)) if low>0 else math.inf
        self.streak=self.streak+1 if self.bound <= self.epsilon else 0
        if self.streak >= self.hold and self.first_confirmation is None:
            self.first_confirmation=dict(update=self.updates,observation=self.observations)
        return self.eta

    def ready(self):
        return self.streak >= self.hold


class FastFreezeController(OnlineController):
    """Keep original choices and stopping rule, reduce repeated Python work."""
    def __init__(self,prediction,gpu,policy="probe_freeze",epsilon=.2,max_probes=64):
        if policy != "probe_freeze":
            raise ValueError("fast controller supports probe_freeze")
        self.policy=policy
        self.prediction=dict(prediction)
        self.gpu=dict(gpu)
        self.states={op:FastStopState(epsilon) for op in prediction}
        self.frozen=dict.fromkeys(prediction,False)
        self.pending={op:prediction[op]>=gpu[op] for op in prediction}
        self.confirmed=dict.fromkeys(prediction,None)
        self.probes=dict.fromkeys(prediction,0)
        self.max_probes=max_probes
        self.calls=0
