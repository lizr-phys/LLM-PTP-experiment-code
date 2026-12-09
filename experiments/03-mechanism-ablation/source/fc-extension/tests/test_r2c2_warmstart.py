import unittest
from paise.r2c2_warmstart import WarmStartFeedback


class WarmStartTests(unittest.TestCase):
    def test_uses_no_incomplete_window_and_corrects_initial_bias(self):
        state = WarmStartFeedback(.8, 8)
        for _ in range(7):
            self.assertEqual(state.observe(100, 1), 1)
        self.assertEqual(state.observe(100, 1), 100)
        self.assertEqual(state.observations, 8)
        self.assertEqual(state.updates, 1)

    def test_retains_smoothing_after_first_window(self):
        state = WarmStartFeedback(.8, 2)
        state.observe(10, 1)
        self.assertEqual(state.observe(10, 1), 10)
        self.assertEqual(state.observe(30, 1), 12)
        self.assertEqual(state.observe(30, 1), 15.6)


if __name__ == "__main__":
    unittest.main()
