import json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/"src"))
from paise.model import SPECS
from paise.hardware import Hardware
from paise.scheduler import StaticScheduler
from paise.statistics import Statistics
hw=Hardware(root/"configs/hardware/baseline.json")
layout=SimpleNamespace(matrices=1,rows=64,cols=256,physical_rows=4096,
                       physical_cols=256,span_rows=3)
scheduler=StaticScheduler(SPECS["gpt2_small"],hw,3,1)
beneficial=scheduler.decide("qkv",layout,10**9,10**6,10**7,64*256*2)
expensive=scheduler.decide("ffn_up",layout,10**9,10**6,10**15,64*256*2)
assert beneficial.resource=="pim" and expensive.resource=="gpu"
plan=scheduler.allocate([beneficial,expensive])
assert plan["allocated_rows"]==36 and all(p["qkv"]=="pim" and p["ffn_up"]=="gpu" for p in plan["plan"].values())
none=StaticScheduler(SPECS["gpt2_small"],hw,1024,1)
assert none.decide("qkv",layout,10**9,10**6,10**7,64*256*2).resource=="gpu"
class DiagnosticClock:
    hw=hw
    tick=0
    def now(self):return self.tick
    def elapse(self,n):self.tick+=n
clock=DiagnosticClock();stat=Statistics(clock);stat.phase="decode";stat.token=0;stat.start=0
stat.record("a","dla",0,0,10,read_bytes=32,write_bytes=32)
stat.record("b","pim_compute",0,10,30);stat.end=30
with tempfile.TemporaryDirectory(dir=root/"build") as path:
    summary=stat.finish(path);assert summary["simulated_ticks"]==30
    assert summary["tokens"][0]["dla_ticks"]==10
    stat.events[1]["start_tick"]=9
    try:stat.finish(path)
    except RuntimeError:pass
    else:raise AssertionError("Overlapping intervals accepted")
print("SCHEDULER_STATS_RESULT",json.dumps(dict(passed=True,scope="unit arithmetic; not simulator timing",allocated_rows=36)))
