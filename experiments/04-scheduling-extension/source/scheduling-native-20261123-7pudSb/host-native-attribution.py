"""Attribute host wall time without changing the simulated PIM calls."""
from collections import Counter
from functools import wraps
import json
from pathlib import Path
from runpy import run_path
from time import monotonic

from paise.study_backend import StudyBackend
from paise import active_study

here=Path(__file__).resolve().parent
frozen=here.parent/"scheduling-scale-20261122-3B8ksf/frozen-kv.py"
stack=[]
times=Counter()
calls=Counter()


def measure(owner,name,category):
    func=getattr(owner,name)

    @wraps(func)
    def wrapper(*args,**kwargs):
        started=monotonic()
        stack.append([category,0.0])
        try:
            return func(*args,**kwargs)
        finally:
            elapsed=monotonic()-started
            _,inner=stack.pop()
            times[category]+=elapsed-inner
            calls[category]+=1
            if stack:
                stack[-1][1]+=elapsed
    setattr(owner,name,wrapper)


for key,category in (("query","native_query_including_input_packing"),
                     ("load","native_load_including_input_packing"),
                     ("update","native_update"),("_synchronize","native_sync_idle")):
    measure(StudyBackend,key,category)
measure(active_study,"packed_attention","independent_packed_oracle")
ref=json.loads((here/"host-pim-original.json").read_text())["receipt"]
api=run_path(str(frozen))
begin=monotonic()
receipt=api["run"]("llama2_7b",1,128,256,[1,8,16],46302)
elapsed=monotonic()-begin
if receipt!=ref or stack:
    raise ValueError("Timing instrumentation changed the simulated receipts")
result=dict(status="passed",scope="host wall time instrumented on B1 C128; cycles match uninstrumented original",
            elapsed_wall_seconds=elapsed,components_wall_seconds=dict(times),
            unattributed_wall_seconds=elapsed-sum(times.values()),calls=dict(calls),
            simulator_receipt_bitwise_match=True)
with (here/"host-native-attribution.json").open("x") as stream:
    json.dump(result,stream,indent=2)
    stream.write("\n")
print(json.dumps(result,indent=2))

