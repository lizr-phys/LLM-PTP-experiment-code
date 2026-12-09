"""Past-only device-decision stopping; unchanged attention and PIM backend."""
from collections import deque
from types import SimpleNamespace
import math


class DecisionStopController:
    """Collect useful tasks until a conditional latency envelope separates devices.

    The range envelope is a stationarity heuristic, not a probability guarantee.
    Unlike the original EMA freeze, this stops on device separation rather than
    convergence to a prescribed prediction-error percentage. No reference mean,
    injected-bias value, warmup observation, or future measurement is accepted.
    """
    def __init__(self, prediction, gpu, policy="probe_freeze", epsilon=None,
                 max_probes=64, window=8):
        if policy != "probe_freeze":
            raise ValueError("decision stop supports probe_freeze only")
        if not isinstance(window, int) or window < 2 or max_probes < window:
            raise ValueError("invalid observation budget")
        if prediction.keys() != gpu.keys() or not prediction:
            raise ValueError("operator mismatch")
        if any(not math.isfinite(v) or v <= 0
               for table in (prediction, gpu) for v in table.values()):
            raise ValueError("latencies must be finite and positive")
        self.prediction = dict(prediction)
        self.gpu = dict(gpu)
        self.window = window
        self.max_probes = max_probes
        self.states = {
            op: SimpleNamespace(
                feedback=SimpleNamespace(eta=1.0, observations=0, updates=0),
                values=deque(maxlen=window), bound=None, interval=None, streak=0,
                estimate_ticks=None, latency_interval_ticks=None)
            for op in prediction
        }
        self.frozen = dict.fromkeys(prediction, False)
        self.pending = dict.fromkeys(prediction, True)
        self.confirmed = dict.fromkeys(prediction, None)
        self.probes = dict.fromkeys(prediction, 0)
        self._choices = dict.fromkeys(prediction, "pim")
        self.calls = 0

    def choose(self):
        return self._choices.copy()

    def observe(self, op, resource, actual, step):
        if resource != "pim" or self.frozen[op]:
            return
        if not math.isfinite(actual) or actual <= 0:
            raise ValueError("latency must be finite and positive")
        state = self.states[op]
        self.calls += 1
        self.probes[op] += 1
        state.feedback.observations += 1
        state.values.append(actual)
        if len(state.values) < self.window:
            return
        estimate = sum(state.values) / self.window
        state.estimate_ticks = estimate
        state.feedback.eta = estimate / self.prediction[op]
        state.feedback.updates += 1
        low = min(state.values)
        high = max(state.values)
        span = high - low
        low = max(1.0, low - 2 * span - 1)
        high = high + 2 * span + 1
        state.latency_interval_ticks = (low, high)
        state.interval = (low / self.prediction[op], high / self.prediction[op])
        state.bound = max(abs(estimate / low - 1), abs(estimate / high - 1))
        device = "pim" if high < self.gpu[op] else "gpu" if low >= self.gpu[op] else None
        state.streak = 1 if device is not None else 0
        if device is not None:
            self._choices[op] = device
            self.frozen[op] = True
            self.pending[op] = False
            self.confirmed[op] = step
        elif self.probes[op] >= self.max_probes:
            self.pending[op] = False
            self._choices[op] = "pim" if estimate < self.gpu[op] else "gpu"

    def report(self):
        return {
            op: dict(
                eta=s.feedback.eta, observations=s.feedback.observations,
                updates=s.feedback.updates, bound=s.bound, interval=s.interval,
                estimate_ticks=s.estimate_ticks,
                latency_interval_ticks=s.latency_interval_ticks,
                frozen=self.frozen[op], confirmed_step=self.confirmed[op],
                initial_GPU_probe_count=self.probes[op],
                probe_budget_exhausted=self.probes[op] >= self.max_probes and not self.frozen[op],
                selected_device=self._choices[op], window=self.window,
                stopping="past latency range envelope wholly on one side of GPU cost",
                error_percentage_is_not_stopping_target=True,
                envelope_is_conditional_stationarity_heuristic=True)
            for op, s in self.states.items()
        }


def run(argv):
    """Reuse the matched physical driver with resident Algorithm1 plans."""
    import json
    from pathlib import Path
    from . import r2c2_matched as matched
    parent_controller = matched.OnlineController
    parent_plans = matched.paper_plans

    def controller(prediction, gpu, policy, epsilon, max_probes=64):
        if policy == "probe_freeze":
            return DecisionStopController(prediction, gpu, policy, None, max_probes)
        return parent_controller(prediction, gpu, policy, epsilon, max_probes)

    def resident(block, hw, cal, reference_rows, bias, horizons, init_events):
        proxy = SimpleNamespace(pim=hw.pim, pack_cost=lambda *a: SimpleNamespace(upper_ticks=0))
        plans = parent_plans(block, proxy, cal, reference_rows, bias, horizons, [])
        for item in plans.values():
            item["initialization_is_sunk_for_shared_resident_KV"] = True
        return plans

    matched.OnlineController = controller
    matched.paper_plans = resident
    try:
        matched.run(argv)
    finally:
        matched.OnlineController = parent_controller
        matched.paper_plans = parent_plans
    out = Path(argv[argv.index("--output") + 1])
    p = out / "result.json"
    result = json.loads(p.read_text())
    policy = argv[argv.index("--policy") + 1]
    result["policy"] = "decision_stop_w8" if policy == "probe_freeze" else policy
    result["initialization_is_sunk_in_placement_score"] = True
    result["actual_initialization_time_retained"] = True
    result["decision_stop_window"] = 8 if policy == "probe_freeze" else None
    result["epsilon_is_unused_for_decision_stop"] = policy == "probe_freeze"
    result["stopping_reference_or_bias_access"] = False
    p.write_text(json.dumps(result, indent=2) + "\n")
