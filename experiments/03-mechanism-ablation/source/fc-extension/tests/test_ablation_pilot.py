"""A/B pilot accounting and isolation gates; not performance evidence."""
import json,sys,unittest
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
from paise.ablation_pilot import AtuIngress,PilotExecutor,ResourceClock
from paise.model import SPECS
from paise.hardware import Hardware,Cost
from paise.layout import Layout,ColumnSequentialLayout
from paise.statistics import Statistics
from paise.r2c2_feedback import EMAFeedback

P=dict(management_granularity_bytes=16384,mapping_entry_bytes=16,
    table_copies_reserved=2,sram_budget_bytes=1048576,streaming_buffer_bytes=65536,
    lookup_latency_cycles=1,lookup_ports=1,routed_fp16_lanes_per_cycle=16,
    local_buffer_bytes_per_cycle=64)

class PilotTests(unittest.TestCase):
    def setUp(self):
        self.hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    def test_zero_fill_and_broadcast_are_both_billed(self):
        atu=AtuIngress(self.hw,P)
        layout=Layout(12,1024,64,64,4)
        cost=atu.input_cost(layout,64)
        self.assertGreater(cost.upper_ticks,0)
        self.assertEqual(atu.work["zero_bytes"],layout.physical_rows//64*layout.physical_cols*2)
        self.assertEqual(atu.work["routed_fp16_lanes"],12*16*64)
        self.assertGreater(cost.write_bytes,atu.work["zero_bytes"])
    def test_lut_missing_or_traffic_mismatch_is_not_free(self):
        ex=object.__new__(PilotExecutor)
        ex.service={"components":{"missing":dict(samples=0,ticks_max=0,read_bytes=[],write_bytes=[]),
            "write":dict(samples=48,ticks_max=1000,read_bytes=[],write_bytes=[32])}}
        with self.assertRaises(ValueError):ex.component("missing",32,"read")
        with self.assertRaises(ValueError):ex.component("write",64,"write")
        self.assertEqual(ex.component("write",32,"write"),1000)
    def test_sram_budget_counts_both_tables_and_buffer(self):
        atu=AtuIngress(self.hw,P)
        layouts={"k":Layout(12,1024,64,64,4),
                 "v":ColumnSequentialLayout(12,64,1024,64,1)}
        footprint=atu.footprint(layouts,12)
        self.assertEqual(footprint["reserved_table_bytes"],
            footprint["mapping_entries"]*16*2)
        self.assertEqual(footprint["accounted_sram_bytes"],footprint["reserved_table_bytes"]+65536)
        bad=AtuIngress(self.hw,dict(P,sram_budget_bytes=1))
        with self.assertRaises(ValueError):bad.footprint(layouts,12)
    def test_unapproved_C_cannot_silently_be_enabled(self):
        clock=ResourceClock(self.hw)
        plan=dict(input_length=128,pim_kv_capacity=1024)
        with self.assertRaises(ValueError):
            PilotExecutor(SPECS["gpt2_small"],self.hw,Statistics(clock),plan,{"C":True},1,{},object)
    def test_prediction_work_is_not_counted_as_execution(self):
        ex=object.__new__(PilotExecutor)
        ex.hw=self.hw;ex.spec=SPECS["gpt2_small"];ex.arm={"A":True}
        ex.layouts={(0,"attention_scores"):Layout(12,1024,64,64,4)}
        ex.atu=AtuIngress(self.hw,P);ex.prediction_cache={}
        ex.service={"components":{name:dict(samples=48,ticks_max=1000)
            for name in ("as.kernel","as.readback","as.wait")}}
        ex.estimate_transform=lambda *a:Cost(0,0,0,1,0,0,1,1)
        before=Counter(ex.atu.work)
        inp,output,service=ex.prepare_transforms("attention_scores",128)
        self.assertEqual(ex.atu.work,before)
        self.assertEqual(output.upper_ticks,1)
        self.assertGreater(inp.upper_ticks,0);self.assertEqual(service,3000)
        ex.atu.input_cost(ex.layouts[(0,"attention_scores")],64)
        self.assertGreater(ex.atu.work["modeled_ticks"],0)
    def test_disabled_feedback_uses_frozen_choice_even_when_eta_changes(self):
        ex=object.__new__(PilotExecutor)
        ex.hw=self.hw;ex.arm={"B":False}
        ex.feedback={(0,"attention_scores"):EMAFeedback(.8,8)}
        ex.feedback[(0,"attention_scores")].eta=100
        ex.frozen_choices={("attention_scores",128):"pim"}
        ex.prepare_transforms=lambda *a:(Cost(0,0,0,1,0,0,1,1),Cost(0,0,0,1,0,0,1,1),1)
        ex.gpu_attention_cost=lambda *a:Cost(0,0,0,5,0,0,5,5)
        clock=ResourceClock(self.hw);ex.stats=Statistics(clock)
        self.assertEqual(ex.choose(0,"attention_scores",128)[0],"pim")
        self.assertGreater(clock.now(),0)
        ex.arm["B"]=True
        self.assertEqual(ex.choose(0,"attention_scores",128)[0],"gpu")
        self.assertEqual(ex.feedback[(0,"attention_scores")].observations,0)
    def test_frozen_configuration_has_no_manufactured_prediction_bias(self):
        study=ROOT/"results/ablation-pilot-20261104"
        plan=json.loads((study/"plan.json").read_text())
        self.assertEqual(plan["B_assumptions"]["initial_prediction_bias"],0)
        self.assertEqual(plan["output_length"],16)
        self.assertTrue(all(not arm["C"] for arm in plan["arms"]))
        self.assertFalse(plan["formal_four_arm_completed"])
if __name__=="__main__":unittest.main()

