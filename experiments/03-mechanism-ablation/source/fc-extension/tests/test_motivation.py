"""Critical numerical equivalence and diagnostic accounting checks."""
import tempfile,unittest,json
from pathlib import Path
import numpy as np
from paise.layout import Layout,ColumnSequentialLayout
from paise.layout_diagnostic import BalancedKLayout,BalancedVLayout,valid_histogram,update_histogram
from paise.hardware import Hardware
from paise.motivation import error_label,onset,m1_measure,write_csv
from paise.attention_capture import AttentionCapture

ROOT=Path(__file__).resolve().parents[1]
class MotivationTests(unittest.TestCase):
    def test_balanced_k_and_v_are_reversible_nonzero(self):
        rng=np.random.default_rng(7)
        hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
        for cls,shape,group in ((BalancedKLayout,(12,1024,64),4),(BalancedVLayout,(12,64,1024),1)):
            layout=cls(*shape,64,group)
            values=(rng.integers(-7,8,size=shape)/64).astype(np.float16)
            hw.dla_model.pack(layout,values)
            np.testing.assert_array_equal(layout.unpack(),values)
            queries=(rng.integers(-7,8,size=(shape[0],shape[2]))/32).astype(np.float16)
            simulated,_=hw.dla_model.inputs(layout,queries)
            np.testing.assert_array_equal(simulated,layout.inputs(queries))
            actual=np.arange(layout.physical_rows*16,dtype=np.uint16)%127
            simulated,_=hw.dla_model.reduce(layout,actual)
            np.testing.assert_array_equal(simulated,layout.reduce(actual))
    def test_balanced_k_permutation_has_no_aliases(self):
        layout=BalancedKLayout(12,1024,64,64,4)
        for matrix in range(12):
            rows=layout.row_index(matrix,np.arange(1024))
            self.assertEqual(len(np.unique(rows)),1024)
    def test_bank_count_preserves_valid_bytes(self):
        for cls,shape,group,kind in ((Layout,(12,1024,64),4,"k"),(BalancedKLayout,(12,1024,64),4,"k"),
                                    (ColumnSequentialLayout,(12,64,1024),1,"v"),(BalancedVLayout,(12,64,1024),1,"v")):
            layout=cls(*shape,64,group)
            histogram=valid_histogram(layout,kind,129)
            self.assertEqual(histogram.sum(),12*129*64*2)
            values=np.ones((12,64),np.float16)
            words,masks,_=layout.k_update(128,values) if kind=="k" else layout.v_update(128,values)
            updates=update_histogram(layout,words,masks)
            self.assertEqual(updates.sum(),len(words)+sum(mask!=65535 for mask in masks))
    def test_ties_small_errors_and_both_directions(self):
        self.assertFalse(error_label("gpu",100,100,0)["wrong"])
        self.assertFalse(error_label("gpu",103,100,.05)["wrong"])
        self.assertEqual(error_label("gpu",110,100,.05)["direction"],"gpu_should_be_pim")
        self.assertEqual(error_label("pim",100,110,.05)["direction"],"pim_should_be_gpu")
        self.assertRaises(ValueError,error_label,"unknown",1,2,0)
    def test_onset_does_not_turn_no_hit_into_zero(self):
        rows=[dict(context_length=s,slowdown=x) for s,x in [(32,.07),(64,0),(128,.08),(256,.09)]]
        self.assertFalse(onset(rows,.05,3)["observed"])
        rows.append(dict(context_length=512,slowdown=.1))
        hit=onset(rows,.05,3)
        self.assertEqual(hit["first_sampled_context"],128)
        self.assertEqual(hit["confirmed_at_context"],512)
        self.assertFalse(hit["continuous_token_onset_known"])
    def test_capture_prefill_and_decode_selects_causal_rows(self):
        capture=AttentionCapture([1,3,4])
        k=np.ones((1,2,3,8),np.float16)
        q=np.arange(48,dtype=np.float16).reshape(1,2,3,8)
        p=np.arange(18,dtype=np.float16).reshape(1,2,3,3)
        capture.scores(0,k,q,"prefill");capture.values(0,k,p,"prefill")
        capture.scores(0,np.ones((1,2,4,8)),q[:,:,:1,:],"decode")
        capture.values(0,np.ones((1,2,4,8)),np.ones((1,2,1,4)),"decode")
        np.testing.assert_array_equal(capture.arrays["q_s3_l0"],q[:,:,2:3,:])
        np.testing.assert_array_equal(capture.arrays["p_s1_l0"],p[:,:,:1,:1])
        self.assertEqual(capture.arrays["p_s4_l0"].shape,(1,2,1,4))
    def test_m1_fused_accounting_does_not_call_all_dla_pure(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            rows=[];cursor=0
            for name,cat,duration in (("as.input","dla",10),("kv.k.index","dla",20),
                ("as.output","dla",40),("kv.v.merge","dla",5),("qkv","gpu_compute",25)):
                rows.append(dict(name=name,category=cat,duration_ticks=duration,
                    start_tick=cursor,end_tick=cursor+duration,phase="decode",token=0,layer=0))
                cursor+=duration
            write_csv(run/"operators.csv",rows)
            result=dict(model=dict(name="fixture"),mode="paise",input_length=3,output_length=1,
                batch=1,hardware=dict(name="fixture"),offload_policy="as_av",pim_kv_capacity=1024,
                data_kind="accounting_fixture",timing=dict(simulated_ticks=100,tick_hz=1000))
            (run/"result.json").write_text(json.dumps(result))
            summary,_,_=m1_measure(run)
            self.assertEqual(summary["broad_gpu_adaptation_fraction"],.75)
            self.assertEqual(summary["standalone_layout_fraction"],.30)
            self.assertFalse(summary["pure_layout_total_identifiable"])
            result["timing"]["simulated_ticks"]=101
            (run/"result.json").write_text(json.dumps(result))
            self.assertRaises(ValueError,m1_measure,run)

if __name__=="__main__":unittest.main()
