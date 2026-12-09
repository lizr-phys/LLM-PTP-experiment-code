import unittest
from unittest.mock import patch
from pathlib import Path
import json,numpy as np
from paise.ablation_joint import SoftwareFixtureCosts,JointGPUFixtureExecutor,active_v_lookup_grains
from paise.ablation_pilot import PilotExecutor
from paise.ptp_fixture import VRemapFixture
from paise.ptp_address import LayoutRouter
from paise.ptp_resources import WorkEvent
from paise.layout import ColumnSequentialLayout
from paise.hardware import Hardware
ROOT=Path(__file__).resolve().parents[1]
class JointBridgeTests(unittest.TestCase):
    def test_software_grain_query_matches_scalar_lane_router_across_boundaries(self):
        l=ColumnSequentialLayout(1,3,260,1,1);l.pack(np.zeros((1,3,260),np.float16))
        f=VRemapFixture(l,16384,128);router=LayoutRouter(l)
        for pos in (127,128,255,256,259):
            grains={router.route(row*260+pos)[0]//512 for row in range(3)}
            self.assertEqual(active_v_lookup_grains(f,pos),len(grains))
    def test_software_replacement_preserves_full_copy_and_mirror_work(self):
        plan=json.loads((ROOT/"configs/experiments/joint-prototype-fixture-20261105.json").read_text())
        hw=Hardware(ROOT/plan["hardware"]);model=SoftwareFixtureCosts(hw,plan["C_fixture"])
        events=[WorkEvent("mapping.prepare","plan_builds",1),WorkEvent("mapping.clone","table_entry_copies",128),
            WorkEvent("mapping.patch","table_entry_writes",1),WorkEvent("migration.translate","sram_lookups",2),
            WorkEvent("migration.copy","migration_read_bytes",2048),WorkEvent("migration.copy","migration_write_bytes",2048),
            WorkEvent("write.shadow","mirror_route_bytes",32),WorkEvent("write.shadow","mirror_write_bytes",32),
            WorkEvent("mapping.before_switch","drain_checks",1),WorkEvent("mapping.activate","table_switches",1)]
        cost,work=model.incremental(events)
        self.assertEqual(work["migration_read_bytes"],2048);self.assertEqual(work["migration_write_bytes"],2048)
        self.assertEqual(work["mirror_write_bytes"],32)
        self.assertTrue(all(t>0 for t in cost.values()))
        self.assertGreater(cost["migration"],0);self.assertGreater(cost["shadow_update"],0);self.assertGreater(cost["remap_sync"],0)
    def test_unqualified_PIM_choice_stops_instead_of_bypassing_feedback_cost(self):
        ex=object.__new__(JointGPUFixtureExecutor)
        with patch.object(PilotExecutor,"choose",return_value=("pim",1,2,1)):
            with self.assertRaises(ValueError):ex.choose(0,"attention_values",128)
    def test_GPU_attention_keeps_its_canonical_resident_tensor(self):
        ex=object.__new__(JointGPUFixtureExecutor);canonical=object();query=object();result=object()
        with patch.object(PilotExecutor,"attention",return_value=result) as call:
            self.assertIs(ex.attention("attention_values",0,canonical,query),result)
            self.assertIs(call.call_args.args[3],canonical)
if __name__=="__main__":unittest.main()
