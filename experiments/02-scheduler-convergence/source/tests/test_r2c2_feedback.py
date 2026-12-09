import math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paise.r2c2_feedback import EMAFeedback,ideal_updates,stable_span

class FeedbackEvidence(unittest.TestCase):
    def test_closed_form_and_first_crossing(self):
        for lam in (.7,.8,.9):
            for target in (.8,1.2,1.5,2):
                f=EMAFeedback(lam)
                for n in range(1,65):
                    self.assertAlmostEqual(f.observe(target,1),target+(1-target)*lam**n,places=12)
                n=ideal_updates(lam,target,.01)
                self.assertLessEqual(abs(1-target)*lam**n,.01)
                if n:self.assertGreater(abs(1-target)*lam**(n-1),.01)
    def test_matching_each_sample_and_persistence(self):
        f=EMAFeedback(.8,4)
        for scale in (1,2,4):
            self.assertEqual(f.observe(1.5*scale,scale),1)
        self.assertAlmostEqual(f.observe(12,8),1.1)
        self.assertEqual(f.updates,1)
        f.observe(24,16);self.assertEqual(f.updates,2)
    def test_invalid_observation_cannot_change_state(self):
        f=EMAFeedback(.8)
        for actual,predicted in ((0,1),(-1,1),(1,0),(math.nan,1),(math.inf,1)):
            with self.assertRaises(ValueError):f.observe(actual,predicted)
        self.assertEqual(f.observations,0)
    def test_stability_requires_hold_and_preserves_censoring(self):
        rows=[{"eta":1.2,"update":i,"observation":i} for i in range(1,8)]
        self.assertIsNone(stable_span(rows,1.2,.01)["first_update"])
        rows.append({"eta":1.2,"update":8,"observation":8})
        self.assertEqual(stable_span(rows,1.2,.01)["confirmed_observation"],8)
if __name__=="__main__":unittest.main()
