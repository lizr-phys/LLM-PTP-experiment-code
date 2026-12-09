"""Reuse the paired full-graph executor with the first completed-window estimate."""
from .ablation_pilot import NAMES
from .ablation_reviewer import ReviewerExecutor
from .r2c2_warmstart import WarmStartFeedback


class FirstWindowReviewerExecutor(ReviewerExecutor):
    def __init__(self, spec, hardware, stats, plan, arm, batch, profile, reference_class):
        super().__init__(spec, hardware, stats, plan, arm, batch, profile, reference_class)
        settings = plan["B_assumptions"]
        if not arm["B"]:
            raise ValueError("First-window initialization requires feedback")
        self.feedback = {
            (layer, operator): WarmStartFeedback(settings["smoothing"], settings["window"])
            for layer in range(spec.layers) for operator in NAMES
        }
