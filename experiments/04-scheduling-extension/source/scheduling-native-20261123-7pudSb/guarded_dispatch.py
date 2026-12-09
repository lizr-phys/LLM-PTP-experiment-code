"""Cold-start route compiler. Selection is offline; lookup happens once per request."""
from dataclasses import dataclass
from time import thread_time_ns

from admission import NAMES, SPECS
from guarded_cost import build_workload, manuscript_ticks, original_plan


@dataclass(frozen=True)
class Route:
    choice: str
    as_layers: int
    av_layers: int
    as_mode: str
    av_mode: str
    as_capacity: int
    av_capacity: int


LEGACY = Route("manuscript-ema", 0, 0, "incumbent", "incumbent", 0, 0)


def evaluate_menu(planner, hw, shape, calibration, steps, *, setup_penalty_ticks=0,
                  lookup_budget_ticks=0):
    """Choose from the original policy and compiled finite-lifetime hardware plans."""
    if min(setup_penalty_ticks, lookup_budget_ticks)<0:
        raise ValueError("Runtime control costs must be nonnegative")
    model, batch, context = shape
    spec = SPECS[model]
    work = build_workload(planner, hw, shape, steps, calibration)
    original, incentive = original_plan(hw, work, calibration)
    choice = planner.select(hw, spec, batch, context, calibration, steps, True, NAMES)
    k, v, nk, nv = choice
    if nk*k.row_count + nv*v.row_count > hw.pim["data_rows"]:
        raise ValueError("The planned placement exceeds the PIM row budget")
    current = manuscript_ticks(hw, work, calibration, original,
                               incentive, "manuscript-ema")
    proposed = planner.estimate(hw, spec, batch, context, steps, choice, calibration, True)
    startup = setup_penalty_ticks if nk+nv else 0
    if proposed+startup+lookup_budget_ticks < current:
        route = Route("compiled", nk, nv, k.mode if nk else "gpu", v.mode if nv else "gpu",
                      k.profile.capacity if nk else 0, v.profile.capacity if nv else 0)
    else:
        route = LEGACY
    return route, current, proposed, choice


def dispatch(table, shape, fixed_steps):
    """Lookup only verified fixed-length workloads. Unseen shapes retain the incumbent."""
    return table.get((shape, fixed_steps), LEGACY)



def lookup_p95_ns(table, shape, steps, expected):
    # Block timing amortizes the guest's clock-read cost over real dispatches.
    block = 1024
    elapsed = []
    for _ in range(51):
        begin = thread_time_ns()
        for _ in range(block):
            route = dispatch(table, shape, steps)
        elapsed.append(thread_time_ns()-begin)
        if route is not expected:
            raise ValueError("The frequent path changed the approved route")
    p95_total = sorted(elapsed)[48]
    return (p95_total + block - 1) // block
