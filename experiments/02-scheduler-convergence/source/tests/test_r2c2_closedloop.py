import unittest,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.r2c2_closedloop import first_switch
from paise.r2c2_feedback import EMAFeedback
class ClosedLoopTheory(unittest.TestCase):
    def test_first_switch(self):
        for lam in (.7,.8,.9):
            for q in (1.2,5.,100.):
                for theta in (1.01,(1+q)/2,q-1e-4):
                    if theta>=q:continue
                    fb=EMAFeedback(lam,8);first=None
                    for step in range(1,2000):
                        if fb.eta>=theta:first=step;break
                        fb.observe(q,1)
                    self.assertEqual(first,first_switch(lam,q,theta))
    def test_no_future_feedback(self):
        fb=EMAFeedback(.8,8)
        old=fb.eta
        for _ in range(7):fb.observe(2,1);self.assertEqual(fb.eta,old)
        fb.observe(2,1);self.assertAlmostEqual(fb.eta,1.2)
        eta=fb.eta
        # No PIM completion means no observe call; state must remain unchanged.
        for _ in range(20):self.assertEqual(fb.eta,eta)
    def test_threshold_and_never(self):
        self.assertEqual(first_switch(.8,5,.5),1)
        self.assertIsNone(first_switch(.8,5,6))
        self.assertIsNone(first_switch(.8,5,5))
    def test_timing_units(self):
        g=500000;p=2000000;eta=1.5
        u0=g-p
        self.assertEqual(u0-p*(eta-1),g-eta*p)
    def test_error_identity(self):
        for bias in (-.99,-.8,0,.8):
            for lam in (.7,.8,.9):
                q=1/(1+bias);eta=1.
                for n in range(1,100):
                    eta=lam*eta+(1-lam)*q
                    self.assertAlmostEqual(eta*(1+bias)-1,bias*lam**n,places=12)
if __name__=="__main__":unittest.main()
