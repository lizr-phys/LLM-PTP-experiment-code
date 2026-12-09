"""Model validation by geometry, analytic limits and independent data references."""
import copy,json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.dla_trace import Kernel,Memory,Simulator,SRC,DST
from paise.hardware import Hardware
from paise.layout import Layout,ColumnSequentialLayout

class DlaTraceTest(unittest.TestCase):
    def setUp(self):
        self.hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
        self.p=copy.deepcopy(self.hw.data["gpu_trace"])

    def test_geometry_and_transaction_units(self):
        self.assertEqual(self.hw.pim["burst_bytes"],32)
        self.assertEqual(self.p["line_bytes"],64)
        self.assertEqual(self.p["l2_bytes"],8*1024**2)
        self.assertEqual(self.hw.tick_hz//self.hw.gpu_hz,1000)

    def test_coalescing_changes_traffic(self):
        contiguous=Kernel("contiguous",64,[("write",lambda ids:DST+ids*2)])
        scattered=Kernel("scattered",64,[("write",lambda ids:DST+ids*64)])
        sim=Simulator(self.hw.gpu,self.p,self.hw.tick_hz)
        a,b=sim.run([contiguous],"a"),sim.run([scattered],"b")
        self.assertEqual(a["coalesced_write_sectors"],2)
        self.assertEqual(b["coalesced_write_sectors"],64)
        self.assertEqual(a["hbm_write_bytes"],128)
        self.assertEqual(b["hbm_write_bytes"],4096)
        self.assertGreater(b["gpu_cycles"],a["gpu_cycles"])

    def test_half_bandwidth_and_queue_backpressure(self):
        kernel=Kernel("streaming",65536,[("write",lambda ids:DST+ids*2)])
        fast=Simulator(self.hw.gpu,self.p,self.hw.tick_hz).run([kernel],"fast")
        gpu=copy.deepcopy(self.hw.gpu);gpu["memory_bandwidth_GBs"]/=2
        slow=Simulator(gpu,self.p,self.hw.tick_hz).run([kernel],"slow")
        self.assertEqual(fast["hbm_write_bytes"],slow["hbm_write_bytes"])
        self.assertGreater(slow["gpu_cycles"],fast["gpu_cycles"])
        p=copy.deepcopy(self.p);p["max_hbm_requests"]=2
        queued=Simulator(self.hw.gpu,p,self.hw.tick_hz).run([kernel],"queued")
        self.assertGreater(queued["gpu_cycles"],fast["gpu_cycles"])
        self.assertGreater(queued["hbm_queue_wait_cycles"],0)

    def test_clock_conversion_is_not_host_time(self):
        kernel=Kernel("copy",64,[("read",lambda ids:SRC+ids*2),("write",lambda ids:DST+ids*2)])
        a=Simulator(self.hw.gpu,self.p,self.hw.tick_hz).run([kernel],"copy")
        b=Simulator(self.hw.gpu,self.p,self.hw.tick_hz*2).run([kernel],"copy")
        self.assertEqual(a["gpu_cycles"],b["gpu_cycles"])
        self.assertEqual(2*a["simulated_ticks"],b["simulated_ticks"])

    def test_completed_cache_load_and_mshr_merge(self):
        mem=Memory(self.p,64)
        ids=np.array([SRC,SRC+2])
        first=mem.access(0,ids,False)
        second=mem.access(1,ids,False)
        self.assertEqual(first,second)
        self.assertEqual(mem.count["mshr_merges"],1)
        third=mem.access(first+1,ids,False)
        self.assertEqual(mem.count["l2_read_hits"],1)
        self.assertLess(third-(first+1),first)

    def test_future_queue_reservation_does_not_make_cache_visible(self):
        p=copy.deepcopy(self.p);p["max_hbm_requests"]=1
        mem=Memory(p,64)
        mem.access(0,np.array([SRC,SRC+64,SRC+128]),False)
        self.assertEqual(mem.count["l2_read_hits"],0)
        mem.access(1,np.array([SRC]),False)
        self.assertEqual(mem.count["l2_read_hits"],0)
        self.assertEqual(mem.count["mshr_merges"],1)

    def test_nonzero_padding_partial_heads_and_column_blocks(self):
        rng=np.random.default_rng(7)
        for cls,rows,cols,group in [(Layout,65,19,1),(Layout,65,19,4),
                                   (ColumnSequentialLayout,19,257,1)]:
            # Small independent fixture need not instantiate 64 PIM channels.
            actual=cls(5,rows,cols,2,group);reference=cls(5,rows,cols,2,group)
            data=rng.integers(-8,9,(5,rows,cols)).astype(np.float16)/32
            ref=reference.pack(data)
            got,_=self.hw.dla_model.pack(actual,data,token_major=cls is ColumnSequentialLayout)
            np.testing.assert_array_equal(got,ref)
            queries=rng.integers(-8,9,(5,cols)).astype(np.float16)/16
            got,_=self.hw.dla_model.inputs(actual,queries)
            np.testing.assert_array_equal(got,reference.inputs(queries))
            partial=rng.integers(-8,9,(actual.physical_rows,16)).astype(np.float16)/128
            got,_=self.hw.dla_model.reduce(actual,partial.view(np.uint16),rows-1)
            np.testing.assert_array_equal(got,reference.reduce(partial.view(np.uint16),rows-1))
            self.assertGreater(np.count_nonzero(got),0)

    def test_active_input_prefix_and_bias(self):
        layout=ColumnSequentialLayout(5,17,257,2,1)
        queries=np.zeros((5,257),np.float16);queries[:,:3]=np.float16(0.25)
        got,detail=self.hw.dla_model.inputs(layout,queries,3)
        np.testing.assert_array_equal(got,layout.inputs(queries))
        self.assertEqual(detail["read_lane_bytes"],5*layout.channels_per_group*3*2)
        partial=np.full((layout.physical_rows,16),np.float16(0.125))
        bias=np.full((5,17),np.float16(0.5))
        got,_=self.hw.dla_model.reduce(layout,partial.view(np.uint16),bias=bias)
        np.testing.assert_array_equal(got,layout.reduce(partial.view(np.uint16),bias=bias))

    def test_kv_boundary_and_masked_neighbours(self):
        rng=np.random.default_rng(7)
        actual=ColumnSequentialLayout(5,17,257,2,1)
        reference=ColumnSequentialLayout(5,17,257,2,1)
        data=rng.integers(-8,9,(5,17,257)).astype(np.float16)/32
        actual.pack(data);reference.pack(data)
        for position in [0,15,16,255,256]:
            values=np.full((5,17),np.float16((position%7+1)/32))
            (words,masks,payload),_=self.hw.dla_model.prepare_update(actual,position,"v",values)
            self.assertEqual((words,masks,payload),reference.v_update(position,values))
            np.testing.assert_array_equal(actual.image,reference.image)
            old=rng.integers(1,65535,(len(words),16),dtype=np.uint16)
            got=self.hw.dla_model.apply_merge(old,masks,payload)
            for i,mask in enumerate(masks):
                for lane in range(16):
                    self.assertEqual(got[i,lane],payload[16*i+lane] if mask&(1<<lane) else old[i,lane])

    def test_scheduler_initialization_cost_uses_actual_prefill_prefix(self):
        for layout in [Layout(5,65,32,2,4),ColumnSequentialLayout(5,32,65,2,1)]:
            token_major=isinstance(layout,ColumnSequentialLayout)
            source=5*32*3*2
            direct=self.hw.dla_model.pack(layout,None,
                None if token_major else 3,3 if token_major else None,
                token_major=token_major,execute=False)[1]
            cost=self.hw.pack_cost(layout,source)
            self.assertEqual(cost.upper_ticks,direct["simulated_ticks"])
            empty=self.hw.pack_cost(layout,0)
            self.assertEqual(empty.trace.get("hbm_read_bytes",0),0)
            self.assertGreater(empty.trace["hbm_write_bytes"],0)

    def test_bad_clock_and_address_are_rejected(self):
        with self.assertRaises(ValueError):
            Simulator(self.hw.gpu,self.p,self.hw.tick_hz+1)
        sim=Simulator(self.hw.gpu,self.p,self.hw.tick_hz)
        with self.assertRaises(ValueError):
            sim.run([Kernel("invalid",1,[("read",lambda ids:np.array([2**40]))])],"invalid")

if __name__=="__main__":unittest.main()
