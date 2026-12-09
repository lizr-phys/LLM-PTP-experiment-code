import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/"src"))
from paise.layout import Layout
from paise.hardware import Hardware
checks=[]
for group in (1,4):
    data=((np.arange(12*65*64).reshape(12,65,64)%31)-15).astype(np.float16)/32
    layout=Layout(12,65,64,2,group)
    layout.pack(data)
    assert np.array_equal(layout.unpack(),data)
    q=((np.arange(12*64).reshape(12,64)%11)-5).astype(np.float16)/16
    x=layout.inputs(q)
    # Independent physical-lane MAC reference: grouped lanes must not mix heads.
    partial=np.zeros((layout.physical_rows,16),np.float32)
    for c in range(layout.physical_cols):
        partial[:,c%16]+=layout.image[:,c].astype(np.float32)*x[
            np.arange(layout.physical_rows)//64,c].astype(np.float32)
    out=layout.reduce(partial.astype(np.float16).view(np.uint16).ravel())
    ref=np.einsum("mrc,mc->mr",data.astype(np.float32),q.astype(np.float32))
    assert np.max(np.abs(out-ref))<=0.001
    keys=np.ones((12,64),np.float16)/8
    layout.k_update(3,keys);data[:,3,:]=keys
    assert np.array_equal(layout.unpack(),data)
    vlayout=Layout(12,64,65,2,group);vlayout.pack(data.transpose(0,2,1))
    words,masks,values=vlayout.v_update(7,keys)
    assert len(words)==len(set(words)) and any(mask!=65535 for mask in masks)
    expected=data.transpose(0,2,1).copy();expected[:,:,7]=keys
    assert np.array_equal(vlayout.unpack(),expected)
    checks.append(dict(group=group,physical_shape=list(layout.image.shape),passed=True))
base=Hardware(root/"configs/hardware/baseline.json")
half=Hardware(root/"configs/hardware/half_bandwidth.json")
a=base.dla(10**6,500000);b=half.dla(10**6,500000)
assert b.memory_ticks==2*a.memory_ticks
assert b.compute_ticks==a.compute_ticks
assert a.lower_ticks<=a.upper_ticks and b.upper_ticks>a.upper_ticks
print("LAYOUT_HARDWARE_RESULT",json.dumps(dict(layouts=checks,
      base_cost=a.as_dict(),half_cost=b.as_dict(),passed=True)))
