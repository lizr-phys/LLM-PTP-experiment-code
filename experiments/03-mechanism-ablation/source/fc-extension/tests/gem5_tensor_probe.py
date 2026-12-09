"""Short resident-tensor event-clock test, run only inside gem5.opt."""
import argparse,json,site,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0,str(root/"src"))
import numpy as np
from paise.backend import Gem5Backend
from paise.hardware import Hardware
from paise.layout import Layout
p=argparse.ArgumentParser();p.add_argument("--hardware",default="configs/hardware/baseline.json")
a=p.parse_args();hw=Hardware(root/a.hardware);backend=Gem5Backend(hw,root)
layout=Layout(4,64,64,hw.pim["channels"],4)
data=((np.arange(4*64*64).reshape(4,64,64)%7)-3).astype(np.float16)/128
query=((np.arange(4*64).reshape(4,64)%5)-2).astype(np.float16)/8
layout.pack(data);start=backend.now();load=backend.load("kv",layout);load_ticks=backend.now()-start
partial,cycles=backend.run("kv",layout.inputs(query))
def verify(partial,expected):
    got=layout.reduce(partial)
    ref=np.einsum("mrc,mc->mr",expected.astype(np.float32),query.astype(np.float32))
    error=float(np.max(np.abs(got.astype(np.float32)-ref)))
    assert error<=0.001 and np.count_nonzero(got)>0,error
    return error
error=verify(partial,data)
values=np.ones((4,64),np.float16)/32
words,masks,payload=layout.k_update(5,values);data[:,5,:]=values
rmw=backend.update("kv",words,masks,payload,merge_ticks=17000)
partial,_=backend.run("kv",layout.inputs(query));error=max(error,verify(partial,data))
values=np.ones((4,64),np.float16)/16
words,masks,payload=layout.k_update(7,values);data[:,7,:]=values
start=backend.now();backend.ideal_update("kv",words,masks,payload)
assert backend.now()==start
partial,_=backend.run("kv",layout.inputs(query));error=max(error,verify(partial,data))
# Change just one lane; all other heads and columns must keep their old data.
lane=np.zeros(16,np.uint16);lane[0]=np.float16(0.125).view(np.uint16)
data[0,0,0]=np.float16(0.125)
masked=backend.update("kv",[0],[1],lane.tolist(),merge_ticks=17000)
partial,_=backend.run("kv",layout.inputs(query));error=max(error,verify(partial,data))
assert masked[3]>0 and masked[4]>0 and masked[5]>=17
assert load[0]>0 and cycles[1]>0 and cycles[2]>0 and rmw[4]>0 and rmw[5]>=17

# A second resident matrix must preserve nonuniform row order at a nonzero base.
# The old allocator placed it at odd row3, rotating MAC GRF-B slots by four.
subject=Layout(1,128,256,hw.pim["channels"],1)
subject_data=np.zeros((1,128,256),np.float16)
for r in range(128):subject_data[0,r,r]=np.float16((r+1)/256)
subject_query=((np.arange(256)+1)/512).astype(np.float16)[None,:]
subject.pack(subject_data);backend.load("resident_order",subject)
ordered,_=backend.run("resident_order",subject.inputs(subject_query))
got=subject.reduce(ordered).astype(np.float32)
reference=np.einsum("mrc,mc->mr",subject_data.astype(np.float32),subject_query.astype(np.float32))
alignment_error=float(np.max(np.abs(got-reference)))
assert alignment_error<=0.0001,alignment_error
partial,_=backend.run("kv",layout.inputs(query));error=max(error,verify(partial,data))

backend.dump_stats()
print("GEM5_TENSOR_RESULT",json.dumps(dict(passed=True,hardware=hw.data["name"],
    physical_rows=layout.physical_rows,physical_cols=layout.physical_cols,
    load_cycles=load[0],load_ticks=load_ticks,compute_cycles=cycles[1],read_cycles=cycles[2],
    resident_alignment_max_abs_error=alignment_error,
    rmw_cycles=rmw,masked_rmw_cycles=masked,ideal_updates_data_at_zero_time=True,max_abs_error=error,
    scope="Short nonzero tensor service; not full PAISE decoding")))
