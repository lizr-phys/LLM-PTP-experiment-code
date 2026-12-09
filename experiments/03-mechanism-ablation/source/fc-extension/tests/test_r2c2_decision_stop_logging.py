"""Verify every control-state field consumed by the existing physical logger."""
import csv
import io
import json
import unittest
from paise.r2c2_decision_stop import DecisionStopController


class DecisionLoggerTests(unittest.TestCase):
    def test_existing_logger_schema_before_and_after_stop(self):
        c = DecisionStopController({"AS": 1}, {"AS": 120})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=["eta", "bound", "streak", "updates", "observations", "frozen"])
        writer.writeheader()
        for i in range(1, 10):
            c.observe("AS", "pim", 100, i)
            s = c.states["AS"]
            writer.writerow(dict(eta=s.feedback.eta, bound=s.bound, streak=s.streak,
                                 updates=s.feedback.updates, observations=s.feedback.observations,
                                 frozen=c.frozen["AS"]))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(rows[6]["observations"], "7")
        self.assertEqual(rows[7]["streak"], "1")
        self.assertEqual(rows[8]["observations"], "8")
        json.dumps(c.report())

    def test_wrapper_restores_original_driver_on_error(self):
        from paise import r2c2_matched as matched
        from paise.r2c2_decision_stop import run
        original_run = matched.run
        original_controller = matched.OnlineController
        original_plans = matched.paper_plans
        def fail(argv):
            raise RuntimeError("intentional test failure")
        matched.run = fail
        try:
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                run([])
            self.assertIs(matched.OnlineController, original_controller)
            self.assertIs(matched.paper_plans, original_plans)
        finally:
            matched.run = original_run


if __name__ == "__main__":
    unittest.main()
