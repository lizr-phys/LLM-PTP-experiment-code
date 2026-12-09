"""Scientific metric/plot integrity checks independent of PIM latency values."""
import importlib.util,math,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("grid_analysis",P/"scripts/analyze_r2c2_grid.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class MetricChecks(unittest.TestCase):
 def test_noise_free_threshold_and_confirmation_all_21_lambdas(self):
  for h in range(70,91):
   lam=h/100;eta=1.;rows=[]
   for k in range(1,90):
    eta=lam*eta+(1-lam)*1.5
    rows.append({"eta":eta,"update":k,"observation":k+7})
   span=mod.first_span(rows,1.5,.01,8)
   first=math.ceil(math.log(.01/.5)/math.log(lam))
   self.assertEqual(span,{"first_update":first,"confirmed_update":first+7,
        "first_observation":first+7,"confirmed_observation":first+14})
 def test_confirmation_does_not_mean_permanent_stability(self):
  rows=[{"eta":1.5 if 12<=k<=19 else 1.4,"update":k,"observation":k+7} for k in range(1,40)]
  self.assertEqual(mod.first_span(rows,1.5,.01,8)["confirmed_update"],19)
  self.assertGreater(abs(rows[-1]["eta"]-1.5),.01)
 def test_censor_with_seven_final_successes(self):
  rows=[{"eta":1.5 if k>=83 else 1.4,"update":k,"observation":k+7} for k in range(1,90)]
  self.assertIsNone(mod.first_span(rows,1.5,.01,8))
 def test_curve_never_bridges_censored_point(self):
  blocks=mod.contiguous([(70,18),(71,19),(72,None),(73,20),(74,21),(75,None)])
  self.assertEqual(blocks,[[(.7,18),(.71,19)],[(.73,20),(.74,21)]])
if __name__=="__main__":unittest.main()
