"""Explicit resource work; missing service parameters never imply zero cost.

This is a serialized prototype estimator, not a DRAM scheduler or gem5 clock.
"""
from dataclasses import dataclass, asdict
from numbers import Integral
from collections import Counter


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class UnspecifiedCost(ValueError):
    pass


@dataclass(frozen=True)
class WorkEvent:
    operation: str
    resource: str
    units: int
    note: str = ""


@dataclass(frozen=True)
class ServiceRule:
    """Fully pipelined identical service lanes; all values are supplied explicitly.

    A wave of up to ports issues starts every issue_ticks. The final wave takes
    latency_ticks to finish. No inter-event overlap is assumed by WorkLedger.
    """
    units_per_issue: int
    issue_ticks: int
    latency_ticks: int
    ports: int

    def __post_init__(self):
        for name in ("units_per_issue", "issue_ticks", "latency_ticks", "ports"):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))

    def ticks(self, units):
        units = integer(units, "units")
        if not units:
            return 0
        issues = (units + self.units_per_issue - 1) // self.units_per_issue
        waves = (issues + self.ports - 1) // self.ports
        return (waves - 1) * self.issue_ticks + self.latency_ticks


class WorkLedger:
    def __init__(self):
        self.events = []

    def record(self, operation, resource, units, note=""):
        units = integer(units, "units")
        if not operation or not resource:
            raise ValueError("operation and resource must be named")
        if units:
            self.events.append(WorkEvent(operation, resource, units, note))

    def totals(self):
        result = Counter()
        for event in self.events:
            result[event.resource] += event.units
        return dict(sorted(result.items()))

    def estimate(self, rules=None):
        rules = {} if rules is None else rules
        pending = sorted({e.resource for e in self.events if rules.get(e.resource) is None})
        components = Counter()
        for event in self.events:
            rule = rules.get(event.resource)
            if rule is not None:
                if not isinstance(rule, ServiceRule):
                    raise TypeError("service rules must be ServiceRule instances or None")
                components[event.resource] += rule.ticks(event.units)
        return dict(
            total_ticks=None if pending else sum(components.values()),
            unresolved_resources=pending,
            known_component_ticks=dict(sorted(components.items())),
            overlap_policy="serialized prototype service events; no hidden migration",
            formal_performance_ready=False,
        )

    def require_complete(self, rules):
        estimate = self.estimate(rules)
        if estimate["unresolved_resources"]:
            raise UnspecifiedCost(", ".join(estimate["unresolved_resources"]))
        return estimate

    def as_dict(self):
        return dict(events=[asdict(e) for e in self.events], units=self.totals())


def mapping_table_bytes(entries, entry_bits, copies=2):
    """Only fixed mapping entries; buffers/control metadata must be added separately."""
    entries = integer(entries, "entries")
    entry_bits = integer(entry_bits, "entry_bits", 1)
    copies = integer(copies, "copies", 1)
    return copies * ((entries * entry_bits + 7) // 8)

