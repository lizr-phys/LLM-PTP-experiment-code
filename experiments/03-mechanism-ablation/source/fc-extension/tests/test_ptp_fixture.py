"""Boundary/integration tests for the C physical-store bridge and real costs."""
import sys,unittest,json,struct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src")]
from paise.layout import ColumnSequentialLayout
from paise.ptp_fixture import VRemapFixture,FixtureCostModel
from paise.ptp_resources import WorkEvent
from paise.ptp_address import UninitializedRead,MappingFault
from paise.ptp_remap import WouldBlock
from paise.hardware import Hardware
from paise.ablation_fixture import MigrationFixtureExecutor
from paise.ablation_pilot import ResourceClock
from paise.statistics import Statistics

class FixtureBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=json.loads((ROOT/"configs/experiments/c-remap-fixture-20261105.json").read_text())
        cls.hw=Hardware(ROOT/cls.plan["hardware"])
    def make(self):
        l=ColumnSequentialLayout(1,3,260,1,1)
        data=((np.arange(780).reshape(1,3,260)%31)-15).astype(np.float16)/32
        l.pack(data);return l,data,VRemapFixture(l,16384,128)
    def test_shadow_prefix_mirrors_updates_and_consumed_data_crosses_256(self):
        l,canonical,f=self.make();begin=len(f.ledger.events)
        f.prepare();f.fabric.copy_step(64)
        for position in (129,255,256):
            values=np.full((1,3),position/512,np.float16)
            canonical[:,:,position]=values
            l.v_update(position,values);f.update(position,values)
            f.verify(l.image,position,"test_update")
            got=f.read_for_pim(position+1,1,1)
            expected=canonical[:,:,:position+1].transpose(0,2,1).reshape(1,1,position+1,3)
            self.assertEqual(got.tobytes(),expected.tobytes())
        f.fabric.copy_step(448);f.verify(l.image,0,"ready")
        f.fabric.activate();f.verify(l.image,0,"active")
        self.assertEqual(f.fabric.active.generation,1)
        totals=f.ledger.totals()
        self.assertEqual(totals["migration_read_bytes"],16384)
        self.assertEqual(totals["migration_write_bytes"],16384)
        self.assertGreater(totals["mirror_write_bytes"],0)
        cost,work=FixtureCostModel(self.hw,self.plan["C_fixture"]).incremental(f.ledger.events[begin:])
        self.assertGreater(cost["migration"],0);self.assertGreater(cost["shadow_update"],0)
        self.assertGreater(cost["remap_sync"],0);self.assertEqual(work["table_switches"],1)
    def test_untouched_spare_is_uninitialized_and_fixed_capacity_enforced(self):
        _,_,f=self.make();word=f.target_grain*f.fabric.active.words_per_grain
        with self.assertRaises(UninitializedRead):f.memory.read(word,"test")
        with self.assertRaises(MappingFault):f.memory.write(f.memory.capacity_words,bytes(32),"test")
        self.assertFalse(f.memory.initialized[word])
    def test_no_migration_has_no_C_work_but_physical_KV_updates_still_occur(self):
        l,_,f=self.make();begin=len(f.ledger.events)
        x=np.full((1,3),.5,np.float16);l.v_update(128,x);f.update(128,x);f.verify(l.image,0,"off")
        cost,work=FixtureCostModel(self.hw,self.plan["C_fixture"]).incremental(f.ledger.events[begin:])
        self.assertEqual(cost,{});self.assertEqual(f.fabric.completed_migrations,0)
        self.assertGreater(f.ledger.totals()["pim_write_bytes"],0)
    def test_inflight_lease_blocks_copy_and_switch_without_partial_publish(self):
        _,_,f=self.make();f.prepare()
        with f.fabric.request():
            with self.assertRaises(WouldBlock):f.fabric.copy_step(64)
        self.assertEqual(f.fabric.copied_words,0)
        f.fabric.copy_step(512)
        with f.fabric.request():
            with self.assertRaises(WouldBlock):f.fabric.activate()
        self.assertEqual(f.fabric.active.generation,0)
        f.fabric.activate();self.assertEqual(f.fabric.active.generation,1)
    def test_sampler_already_exists_and_writes_only_one_int64_per_row(self):
        ex=object.__new__(MigrationFixtureExecutor)
        ex.spec=type("Spec",(),{"architecture":"gpt2"})()
        ex.hw=self.hw;ex.backend=ResourceClock(self.hw);ex.stats=Statistics(ex.backend)
        ex.calls=[];ex.phase="decode";ex.token=0
        ex.gpu_op("argmax",-1,np.zeros((4,1,50257),np.float16))
        self.assertEqual(len(ex.stats.events),1)
        event=ex.stats.events[0]
        self.assertEqual(event["read_bytes"],4*50257*2);self.assertEqual(event["write_bytes"],4*8)
        self.assertGreater(event["duration_ticks"],0)
    def test_unpriced_C_resource_is_not_silently_zero(self):
        model=FixtureCostModel(self.hw,self.plan["C_fixture"])
        with self.assertRaises(ValueError):
            model.incremental([WorkEvent("migration.copy","unpriced_new_resource",32)])
    def test_fixture_moves_rows_without_claiming_bank_balancing(self):
        _,_,f=self.make()
        self.assertTrue(f.frame_check["channel_bank_column_preserved"])
        self.assertTrue(all(x>0 for x in f.frame_check["row_deltas"]))
        before=f.read_for_pim(128,1,1).tobytes()
        f.prepare();f.fabric.copy_step(512);f.fabric.activate()
        self.assertEqual(before,f.read_for_pim(128,1,1).tobytes())

if __name__=="__main__":unittest.main()
