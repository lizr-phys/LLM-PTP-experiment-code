"""Scientific accounting checks: direct DLA and counterfactual E2E differ."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_m1_study import pair_effect, dla_bucket, CATEGORIES
from run_m1_study import prepare

class M1AccountingTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for mode, total, dla, pim in (("gpu_only", 110, 0, 0),
                                      ("paise", 100, 20, 30), ("ideal", 70, 0, 20)):
            r = dict(mode=mode, decode_ticks=total, decode_ms=total,
                tick_hz=1000, model="example", hardware="example", input_length=1,
                output_length=1, batch=1, seed=7, data_kind="fixture", pim_kv_capacity=1024,
                dla_ms=dla, runtime_dla_fraction=dla/total)
            r.update({c+"_ticks": 0 for c in CATEGORIES})
            r.update(dla_ticks=dla, pim_compute_ticks=pim, gpu_compute_ticks=50 if mode!="gpu_only" else total)
            rows.append(r)
        return rows
    def test_dla_is_not_the_e2e_delta(self):
        effect = pair_effect(self.fixture())
        self.assertAlmostEqual(effect["runtime_dla_fraction"], .2)
        self.assertAlmostEqual(effect["ideal_reduction_fraction"], .3)
        self.assertEqual(effect["pim_compute_delta_ms"], 10)
    def test_reject_unexplained_e2e_delta(self):
        rows=self.fixture();rows[2]["decode_ticks"]-=1
        with self.assertRaises(ValueError): pair_effect(rows)
    def test_kv_components_are_dla_subsets(self):
        self.assertEqual(dla_bucket("kv.v.index"), "kv_index")
        self.assertEqual(dla_bucket("kv.k.merge"), "kv_merge")
        self.assertEqual(dla_bucket("as.output"), "output")
    def test_full_capacity_sequence_limit(self):
        cfg=dict(offload_policy="as_av",modes=["gpu_only","paise","ideal"],
                 input_length=1024,output_length=16,batch_size=1,
                 models=[dict(model="gpt2_small",pim_kv_capacity=1024)],hardware=[])
        with self.assertRaisesRegex(ValueError,"reservation"): prepare(cfg,Path("unused"))

if __name__=="__main__": unittest.main()
