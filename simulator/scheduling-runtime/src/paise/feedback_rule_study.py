"""Explicit interpretations for an unresolved manuscript formula, NOT defaults."""
import math
def feedback_score(rule,static_incentive,predicted_pim,gpu,eta):
    if not all(math.isfinite(float(v)) for v in (static_incentive,predicted_pim,gpu,eta)):
        raise ValueError("finite scores/times required")
    if min(predicted_pim,gpu,eta)<=0:raise ValueError("positive time/correction required")
    if rule=="static":return static_incentive
    if rule=="prose_multiply":return eta*static_incentive
    if rule=="algorithm1_subtract":return static_incentive-predicted_pim*(eta-1)
    if rule=="r2c2_per_call":return gpu-eta*predicted_pim
    raise ValueError("unknown rule; never silently choose a manuscript formula")
