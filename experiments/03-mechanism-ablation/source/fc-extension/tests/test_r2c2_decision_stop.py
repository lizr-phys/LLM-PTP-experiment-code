"""Behavioral tests for stopping on decisions rather than prediction accuracy."""
import unittest
from paise.r2c2_decision_stop import DecisionStopController


class DecisionStopTests(unittest.TestCase):
    def test_requires_complete_past_window_and_ignores_initial_bias(self):
        for prior in (0.1, 10, 10000):
            c = DecisionStopController({"AS": prior}, {"AS": 120})
            for i in range(1, 8):
                c.observe("AS", "pim", 100, i)
                self.assertFalse(c.frozen["AS"])
            c.observe("AS", "pim", 100, 8)
            self.assertTrue(c.frozen["AS"])
            self.assertEqual(c.choose(), {"AS": "pim"})
            self.assertEqual(c.confirmed["AS"], 8)
            self.assertEqual(c.states["AS"].feedback.eta, 100 / prior)

    def test_independent_operators_freeze_and_no_further_updates(self):
        c = DecisionStopController({"AS": 1, "AV": 1}, {"AS": 120, "AV": 80})
        for i in range(1, 9):
            c.observe("AS", "pim", 100, i)
            c.observe("AV", "pim", 100, i)
        self.assertEqual(c.choose(), {"AS": "pim", "AV": "gpu"})
        before = c.report()
        for i in range(9, 33):
            c.observe("AS", "pim", 100000, i)
            c.observe("AV", "gpu", 80, i)
        self.assertEqual(c.report(), before)
        self.assertEqual(c.calls, 16)

    def test_crossing_interval_does_not_claim_confirmation(self):
        c = DecisionStopController({"AS": 1}, {"AS": 100}, max_probes=8)
        for i, value in enumerate([98, 102] * 4, 1):
            c.observe("AS", "pim", value, i)
        self.assertFalse(c.frozen["AS"])
        self.assertIsNone(c.confirmed["AS"])
        self.assertFalse(c.pending["AS"])
        self.assertTrue(c.report()["AS"]["probe_budget_exhausted"])

    def test_ignores_gpu_measurements_and_copies_choices(self):
        c = DecisionStopController({"AS": 1}, {"AS": 100})
        c.observe("AS", "gpu", 100, 1)
        self.assertEqual(c.calls, 0)
        d = c.choose()
        d["AS"] = "gpu"
        self.assertEqual(c.choose()["AS"], "pim")

    def test_window_moves_and_cannot_use_future_data(self):
        c = DecisionStopController({"AS": 1}, {"AS": 100})
        for i, value in enumerate([90, 110] * 4, 1):
            c.observe("AS", "pim", value, i)
        self.assertFalse(c.frozen["AS"])
        for i in range(9, 17):
            c.observe("AS", "pim", 50, i)
        self.assertTrue(c.frozen["AS"])
        self.assertEqual(c.choose()["AS"], "pim")

    def test_rejects_invalid_latencies_and_budget(self):
        for prior in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                DecisionStopController({"AS": prior}, {"AS": 100})
        with self.assertRaises(ValueError):
            DecisionStopController({"AS": 1}, {"AS": 100}, max_probes=7)
        c = DecisionStopController({"AS": 1}, {"AS": 100})
        with self.assertRaises(ValueError):
            c.observe("AS", "pim", 0, 1)


if __name__ == "__main__":
    unittest.main()
