import math,unittest
from paise.feedback_rule_study import feedback_score
class FeedbackRuleTests(unittest.TestCase):
    def test_positive_multiplication_cannot_change_the_static_decision(self):
        for u in (-10.,-.001,0.,.001,10.):
            for eta in (.01,.5,1.,3.,100.):
                self.assertEqual(feedback_score("prose_multiply",u,2.,1.,eta)>0,u>0)
    def test_subtractive_rule_and_per_call_specialization_are_explicit(self):
        G,P,eta=12.,10.,1.5
        self.assertGreater(feedback_score("prose_multiply",G-P,P,G,eta),0)
        self.assertLess(feedback_score("algorithm1_subtract",G-P,P,G,eta),0)
        self.assertEqual(feedback_score("algorithm1_subtract",G-P,P,G,eta),
                         feedback_score("r2c2_per_call",G-P,P,G,eta))
    def test_nonpositive_eta_and_unknown_formula_are_rejected(self):
        for eta in (0.,-1.,math.nan):
            with self.assertRaises(ValueError):feedback_score("prose_multiply",1.,1.,1.,eta)
        with self.assertRaises(ValueError):feedback_score("silently_choose",1.,1.,1.,1.)
if __name__=="__main__":unittest.main()
