import unittest,math
from paise.r2c2_epsilon import StopState,ideal_confirmation
class StopTests(unittest.TestCase):
    def test_analytic_confirmation_counts(self):
        for bias in (-.2,0,.2,-.99):
            for eps in (.005,.01,.02,.05,.1,.2):
                s=StopState("oracle",eps);target=1/(1+bias)
                for m in range(1,100):
                    s.observe(target,1,target)
                    if s.ready():break
                self.assertEqual(m,ideal_confirmation(bias,eps)["observations"])
    def test_no_target_leak(self):
        s=StopState("observed",.01)
        with self.assertRaises(ValueError):
            for _ in range(8):s.observe(1.,1.,1.)
    def test_past_only_bound_contains_stationary_target(self):
        s=StopState("observed",.01);q=1.25
        for _ in range(50):s.observe(q*1000000,1000000)
        self.assertTrue(s.ready());lo,hi=s.interval
        self.assertLessEqual(lo,q);self.assertGreaterEqual(hi,q)
        self.assertGreaterEqual(s.bound,abs(s.feedback.eta/q-1))
    def test_resets_after_violation(self):
        s=StopState("oracle",.01)
        for _ in range(15):s.observe(1,1,1)
        self.assertTrue(s.ready())
        s.observe(100,1,1);self.assertFalse(s.ready())
    def test_budget_not_confirmation(self):
        s=StopState("oracle",1e-8)
        for _ in range(10):s.observe(10,1,10)
        self.assertFalse(s.ready());self.assertIsNone(s.first_confirmation)
if __name__=="__main__":unittest.main()
