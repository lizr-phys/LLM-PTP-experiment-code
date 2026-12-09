#!/usr/bin/env python3
"""Short pure-simulation DLA data generator; no GPU, weights or PIM run needed."""
import argparse,csv,datetime,hashlib,json,platform,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from paise.hardware import Hardware
from paise.layout import Layout,ColumnSequentialLayout

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware",default="configs/hardware/gpu_trace_512.json")
    p.add_argument("--sequence",type=int,default=64)
    p.add_argument("--matrices",type=int,default=12)
    p.add_argument("--head-dim",type=int,default=64)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run numerical work on Ubuntu")
    if min(a.sequence,a.matrices,a.head_dim)<=0 or a.sequence>1024 or a.matrices>128 or a.head_dim>256:
        p.error("Bounded microbenchmark dimensions required")
    out=(ROOT/a.output_dir).resolve()
    if not out.is_relative_to(ROOT):p.error("Outputs stay inside PAISE")
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    state={"status":"running","arguments":vars(a),"scope":"DLA numerical emulation + SIMT trace simulation, not native gfx9 or full decoding"}
    (out/"config.json").write_text(json.dumps(state,indent=2)+"\n")
    try:
        hw=Hardware(ROOT/a.hardware)
        if hw.dla_model is None:raise ValueError("Select a gpu_trace configuration")
        rng=np.random.default_rng(a.seed)
        data=rng.integers(-8,9,(a.matrices,a.sequence,a.head_dim)).astype(np.float16)/32
        rows=[]
        numerical={}
        cases=[("sequential",Layout,a.sequence,a.head_dim,1,False),
               ("interleaving",Layout,a.sequence,a.head_dim,4,False),
               ("column_sequential",ColumnSequentialLayout,a.head_dim,a.sequence,1,True)]
        def save_cost(layout_name,operation,detail):
            cost=hw.trace_cost(detail)
            row=dict(layout=layout_name,operation=operation,numerical_passed=True,
                simulated_ticks=cost.upper_ticks,simulated_seconds=cost.upper_ticks/hw.tick_hz,
                gpu_cycles=detail["gpu_cycles"],read_lane_bytes=detail.get("read_lane_bytes",0),
                write_lane_bytes=detail.get("write_lane_bytes",0),
                hbm_read_bytes=detail.get("hbm_read_bytes",0),hbm_write_bytes=detail.get("hbm_write_bytes",0),
                coalesced_read_sectors=detail.get("coalesced_read_sectors",0),
                coalesced_write_sectors=detail.get("coalesced_write_sectors",0),
                l2_read_hits=detail.get("l2_read_hits",0),mshr_merges=detail.get("mshr_merges",0))
            rows.append(row)
            (out/(layout_name+"-"+operation+".json")).write_text(json.dumps(detail,indent=2)+"\n")
            print("DLA_SIM",layout_name,operation,"cycles",detail["gpu_cycles"],flush=True)
        for name,cls,r,c,group,transpose in cases:
            actual=cls(a.matrices,r,c,hw.pim["channels"],group)
            reference=cls(a.matrices,r,c,hw.pim["channels"],group)
            values=data.transpose(0,2,1) if transpose else data
            ref=reference.pack(values)
            got,detail=hw.dla_model.pack(actual,values,token_major=transpose)
            assert np.array_equal(got.view(np.uint16),ref.view(np.uint16)),"pack mismatch"
            assert np.array_equal(actual.unpack(),values),"unpack mismatch"
            save_cost(name,"pack",detail)
            q=rng.integers(-8,9,(a.matrices,c)).astype(np.float16)/16
            got,detail=hw.dla_model.inputs(actual,q)
            assert np.array_equal(got,reference.inputs(q)),"input mismatch"
            numerical[name+"_input"]=got
            save_cost(name,"input",detail)
            # A nonzero partial-result fixture; real PIM computation is tested separately.
            partial=rng.integers(-8,9,(actual.physical_rows,16)).astype(np.float16)/128
            got,detail=hw.dla_model.reduce(actual,partial.view(np.uint16))
            assert np.array_equal(got,reference.reduce(partial.view(np.uint16))),"reduce mismatch"
            numerical[name+"_output"]=got
            save_cost(name,"output",detail)
            kind="v" if transpose else "k"
            position=min(3,a.sequence-1)
            changed=rng.integers(-8,9,(a.matrices,a.head_dim)).astype(np.float16)/64
            (words,masks,payload),detail=hw.dla_model.prepare_update(actual,position,kind,changed)
            ref_words,ref_masks,ref_payload=(reference.v_update(position,changed) if transpose else reference.k_update(position,changed))
            assert words==ref_words and masks==ref_masks and payload==ref_payload,"update packet mismatch"
            assert np.array_equal(actual.image,reference.image),"updated layout mismatch"
            save_cost(name,"kv_index",detail)
            old=rng.integers(1,65535,(len(words),16),dtype=np.uint16)
            got=hw.dla_model.apply_merge(old,masks,payload)
            expected=old.copy();new=np.asarray(payload,np.uint16).reshape(-1,16)
            for i,mask in enumerate(masks):
                for lane in range(16):
                    if mask&(1<<lane):expected[i,lane]=new[i,lane]
            assert np.array_equal(got,expected),"masked merge mismatch"
            save_cost(name,"kv_merge",hw.dla_model.merge(masks))
        with (out/"operations.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
        np.savez(out/"numerical.npz",**numerical)
        state.update(status="passed",passed=True,hardware=hw.data,timing_status=hw.timing_status,
            operations=rows,numerical_checks=15,host_gpu_required=False,native_gfx9_isa=False,
            full_model_decoding_verified=False,wall_seconds=time.perf_counter()-start,
            versions=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
                git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()),
            source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [ROOT/a.hardware,ROOT/"src/paise/dla_trace.py",ROOT/"src/paise/hardware.py",Path(__file__)]})
        (out/"result.json").write_text(json.dumps(state,indent=2)+"\n")
        print("DLA_SIM_RESULT",out,state["status"],flush=True)
        return 0
    except Exception as error:
        state.update(status="failed",error=str(error),wall_seconds=time.perf_counter()-start)
        (out/"result.json").write_text(json.dumps(state,indent=2)+"\n")
        traceback.print_exc()
        return 1

if __name__=="__main__":raise SystemExit(main())
