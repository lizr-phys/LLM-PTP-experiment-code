import unittest
from paise.r2c2_matched import OnlineController,controlled_components

class MatchedPolicyTest(unittest.TestCase):
    def test_original_online_cannot_learn_from_GPU(self):
        c=OnlineController({'AS':1000000},{'AS':800000},'online',.2)
        for i in range(32):
            r=c.choose()['AS'];self.assertEqual(r,'gpu');c.observe('AS',r,800000,i+1)
        self.assertEqual(c.calls,0);self.assertEqual(c.states['AS'].feedback.eta,1)
    def test_freeze_preserves_early_useful_switch(self):
        c=OnlineController({'AS':10000},{'AS':300000},'online_freeze',.2)
        selected=[]
        for i in range(32):
            r=c.choose()['AS'];selected.append(r);c.observe('AS',r,1000000,i+1)
        self.assertEqual(selected[:9],['pim']*9);self.assertEqual(selected[9:],['gpu']*23)
        self.assertFalse(c.frozen['AS'])
    def test_looser_stop_saves_feedback_without_device_change(self):
        results=[]
        for eps in [.01,.2]:
            c=OnlineController({'AS':1000000},{'AS':800000},'probe_freeze',eps)
            selected=[]
            for i in range(64):
                r=c.choose()['AS'];selected.append(r);c.observe('AS',r,600000,i+1)
            self.assertTrue(c.frozen['AS']);results.append((c.calls,selected))
        self.assertLess(results[1][0],results[0][0]);self.assertEqual(results[0][1],results[1][1])
    def test_unhelpful_probe_is_charged_to_normal_work(self):
        c=OnlineController({'AS':1000000},{'AS':500000},'probe_freeze',.2)
        selected=[]
        for i in range(64):
            r=c.choose()['AS'];selected.append(r);c.observe('AS',r,900000,i+1)
        self.assertGreater(selected.count('pim'),0);self.assertEqual(selected[-1],'gpu')
        self.assertGreater(sum(900000 if x=='pim' else 500000 for x in selected),64*500000)
    def test_budget_does_not_fabricate_confirmation(self):
        c=OnlineController({'AS':1000000},{'AS':1000},'probe_freeze',.000001,max_probes=2)
        for i in range(2):
            self.assertEqual(c.choose()['AS'],'pim');c.observe('AS','pim',2000000,i+1)
        self.assertFalse(c.pending['AS']);self.assertFalse(c.frozen['AS']);self.assertIsNone(c.confirmed['AS'])
        self.assertEqual(c.choose()['AS'],'gpu')
    def test_full_cost_stress_keeps_both_components_positive(self):
        for bias in [-.99,-.2,0,.2,.8]:
            service,dla=controlled_components(2000000,1500000,bias)
            self.assertGreater(service,0);self.assertGreater(dla,0)
            self.assertAlmostEqual(service+dla,(1+bias)*2000000)
        with self.assertRaises(ValueError):controlled_components(1,2,0)
if __name__=='__main__':unittest.main()
