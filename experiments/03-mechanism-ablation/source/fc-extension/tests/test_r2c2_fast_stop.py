import unittest
import random
import weakref
from paise.r2c2_epsilon import StopState
from paise.r2c2_fast_stop import FastStopState


class FastStopTests(unittest.TestCase):
    def test_matches_original_state_on_noisy_and_nonstationary_observations(self):
        rng=random.Random(20261107)
        for epsilon in (.01,.05,.2,.8):
            slow=StopState("observed",epsilon)
            fast=FastStopState(epsilon)
            for i in range(120):
                actual=1000+rng.randrange(-300,301)+(600 if i>=60 else 0)
                predicted=7
                slow.observe(actual,predicted)
                fast.observe(actual,predicted)
                for field in ("eta","observations","updates"):
                    self.assertEqual(getattr(fast.feedback,field),getattr(slow.feedback,field))
                for field in ("streak","bound","interval","first_confirmation"):
                    self.assertEqual(getattr(fast,field),getattr(slow,field))
                self.assertEqual(fast.ready(),slow.ready())

    def test_state_has_no_reference_cycle(self):
        state=FastStopState(.2)
        reference=weakref.ref(state)
        self.assertIs(state.feedback,state)
        del state
        self.assertIsNone(reference())

    def test_rejects_invalid_feedback(self):
        for value in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                FastStopState(.2).observe(value,10)


if __name__=="__main__":
    unittest.main()
