"""Clock unit regression: 1.2GHz must use exact cycles and seconds, not ps assumptions."""
import json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.hardware import Hardware
from paise.statistics import Statistics
base=Hardware(ROOT/"configs/hardware/baseline.json")
paper=Hardware(ROOT/"configs/hardware/aquabolt_clock_mapping.json")
assert base.pim_cycle_ns==1
assert abs(paper.pim_cycle_ns-5/6)<1e-14
assert paper.tick_hz==1_200_000_000_000
assert paper.pim["cycle_ticks"]==1000
class Clock:
    hw=paper
clock=Clock()
stat=Statistics(clock);stat.phase="decode";stat.token=0
stat.start=0;stat.end=paper.tick_hz
stat.record("one_second","pim_compute",0,0,paper.tick_hz)
with tempfile.TemporaryDirectory(dir=ROOT/"build") as directory:
    result=stat.finish(directory)
assert result["simulated_seconds"]==1.0
assert result["tick_hz"]==paper.tick_hz
for mutate in ["clock","mapping"]:
    data=json.loads((ROOT/"configs/hardware/aquabolt_clock_mapping.json").read_text())
    if mutate=="clock":data["pim"]["cycle_ticks"]=1200
    else:data["pim"]["mapping"]="Scheme8"
    with tempfile.NamedTemporaryFile(mode="w",suffix=".json",dir=ROOT/"configs/hardware") as f:
        json.dump(data,f);f.flush()
        try:Hardware(Path(f.name))
        except (AssertionError,ValueError):pass
        else:raise AssertionError("Mismatched INI "+mutate+" accepted")
print("PAPER_CLOCK_RESULT",json.dumps(dict(passed=True,pim_cycle_ns=paper.pim_cycle_ns,
      tick_hz=paper.tick_hz,seconds=1.0,scope="configuration and statistics units; not cycle-simulator validation")))
