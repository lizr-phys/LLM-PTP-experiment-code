"""FP16 halfway regression: add bias before the single final cast."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.active_output import AttentionOutput
from paise.hardware import Hardware
from paise.layout import Layout
layout=Layout(1,1,16,64,1)
selected=AttentionOutput.from_layout(layout,1)
partial=np.zeros((selected.rows.size,16),dtype=np.float16)
partial[0,:2]=(1.0,2.0**-11)
bias=np.array([2.0**-12],dtype=np.float16)
actual=selected.reduce(partial.view(np.uint16),bias)
full=np.zeros((layout.physical_rows,16),dtype=np.float16)
full[selected.rows]=partial
expected=layout.reduce(full.view(np.uint16),bias=bias[None,:])
wrong=(selected.reduce(partial.view(np.uint16)).astype(np.float32)+bias).astype(np.float16)
assert actual.tobytes()==expected.tobytes()
assert actual.tobytes()!=wrong.tobytes()
assert actual.item()==1.0+2.0**-10
hw=Hardware(ROOT/"configs/hardware/gpu_trace_iccd_1000.json")
with_bias=selected.cost(hw,bias)
without_bias=selected.cost(hw)
assert with_bias.read_bytes-without_bias.read_bytes==bias.nbytes
record=dict(passed=True,actual=actual.item(),cast_before_bias=wrong.item(),
            bias_read_bytes=with_bias.read_bytes-without_bias.read_bytes,
            scope="Correctness regression, excluded from performance measurements")
print(json.dumps(record,indent=2))
