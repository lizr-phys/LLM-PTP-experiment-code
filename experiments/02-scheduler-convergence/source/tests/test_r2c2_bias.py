import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paise.r2c2_bias import BIASES,LAMBDAS,ideal_confirm,summarize
from paise.r2c2_feedback import EMAFeedback
class BiasTests(unittest.TestCase):
 def test_all_biases_and_lambdas_constant(self):
  for l in LAMBDAS:
   for b in BIASES:
    p=100*(1+b/100);f=EMAFeedback(l,8);rows=[]
    for obs in range(1,513):
     eta=f.observe(100,p)
     rows.append(dict(update=f.updates,observation=obs,relative_error_signed=eta*p/100-1))
    s=summarize(rows)
    self.assertEqual(s["confirmed_update"],ideal_confirm(l,b))
    self.assertEqual(s["confirmed_observation"],ideal_confirm(l,b)+7)
    self.assertTrue(s["sustained_to_end"])
 def test_signed_symmetry_without_noise(self):
  for l in LAMBDAS:
   for b in (5,10,20,30,50,80):self.assertEqual(ideal_confirm(l,b),ideal_confirm(l,-b))
 def test_noise_normalization_and_paired_differences(self):
  mu=100.;l=.8;deltas=(-.8,-.05,0,.05,.8);track={}
  for d in deltas:
   f=EMAFeedback(l,8);p=mu*(1+d);z=d;raw=[]
   for i in range(100):
    t=100+(i%10-4.5);raw.append(t)
    eta=f.observe(t,p)
    if i>=7:
     z=l*z+(1-l)*(sum(raw[-8:])/8/mu-1)
     self.assertAlmostEqual(eta*p/mu-1,z,places=12)
   track[d]=eta*p/mu-1
  for d in deltas:self.assertAlmostEqual(track[d]-track[0],d*l**93,places=12)
 def test_not_confirmed_with_seven_eligible_successes(self):
  rows=[dict(update=i,observation=i+7,relative_error_signed=0) for i in range(1,8)]
  self.assertTrue(summarize(rows)["censored"])
 def test_later_exit_is_reported(self):
  rows=[dict(update=i,observation=i+7,relative_error_signed=0 if i<=8 else .02) for i in range(1,20)]
  s=summarize(rows);self.assertEqual(s["confirmed_update"],8)
  self.assertFalse(s["sustained_to_end"]);self.assertEqual(s["later_exit_count"],11)
 def test_zero_error_requires_confirmation(self):self.assertEqual(ideal_confirm(.8,0),8)
if __name__=="__main__":unittest.main()
