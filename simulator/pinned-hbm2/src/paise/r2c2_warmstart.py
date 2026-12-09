"""Ablation: initialize the EMA from its first complete observed window."""
from .r2c2_feedback import EMAFeedback


class WarmStartFeedback(EMAFeedback):
    def observe(self, actual, predicted):
        first_window = self.updates == 0
        super().observe(actual, predicted)
        if first_window and self.updates == 1:
            self.eta = sum(self.ratios) / len(self.ratios)
        return self.eta
