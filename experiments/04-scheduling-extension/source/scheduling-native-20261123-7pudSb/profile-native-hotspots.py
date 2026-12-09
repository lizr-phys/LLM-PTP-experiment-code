"""Sample host PC addresses during native queries and confirm simulator equivalence."""
import bisect
from collections import Counter
import ctypes as c
from functools import lru_cache
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from time import monotonic

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"scheduling-scale-20261122-3B8ksf"
sys.path.insert(0,str(OLD))


@lru_cache(maxsize=None)
def symbols(path):
    proc=subprocess.run(["nm","-S","-n","-C",path],capture_output=True,text=True,check=False)
    rows=[]
    for line in proc.stdout.splitlines():
        tokens=line.split(maxsplit=3)
        if len(tokens)!=4 or len(tokens[2])!=1:
            continue
        try:
            address,size=int(tokens[0],16),int(tokens[1],16)
        except ValueError:
            continue
        if tokens[2].lower() in ("t","w") and size>0:
            rows.append((address,address+size,tokens[3]))
    rows.sort()
    return [row[0] for row in rows],rows


def active_symbols(probe,n):
    counts=Counter()
    objects=Counter()
    for i in range(n):
        disk,symbol,offset=c.c_char_p(),c.c_char_p(),c.c_size_t()
        status=probe.sample_location(i,c.byref(disk),c.byref(symbol),c.byref(offset))
        if status<0:
            raise ValueError("Invalid CPU sample index")
        if status==0 or disk.value is None:
            counts[("unknown","unknown")]+=1
            continue
        path=disk.value.decode(errors="replace")
        obj=Path(path).name
        objects[obj]+=1
        resolved=symbol.value.decode(errors="replace") if symbol.value else "unknown"
        if obj=="libpaise_study.so":
            starts,rows=symbols(path)
            j=bisect.bisect_right(starts,offset.value)-1
            if j>=0:
                _,finish,name=rows[j]
                if offset.value<finish:
                    resolved=name
        counts[obj,resolved]+=1
    return counts,objects


def main():
    period=10000
    probe=c.CDLL(str(HERE/"host-sample"/"sample.so"))
    probe.sample_start.argtypes=[c.c_uint]
    probe.sample_start.restype=c.c_int
    probe.sample_stop.argtypes=[]
    probe.sample_stop.restype=c.c_int
    probe.sample_location.argtypes=[c.c_uint,c.POINTER(c.c_char_p),c.POINTER(c.c_char_p),c.POINTER(c.c_size_t)]
    probe.sample_location.restype=c.c_int
    api=run_path(str(OLD/"frozen-kv.py"))
    fixed=json.loads((HERE/"host-pim-original.json").read_text())["receipt"]
    started=monotonic()
    if probe.sample_start(period)!=0:
        raise RuntimeError("Could not acquire private-process CPU sampler")
    try:
        receipt=api["run"]("llama2_7b",1,128,256,[1,8,16],46302)
    finally:
        count=probe.sample_stop()
    if count<=0 or receipt!=fixed:
        raise ValueError("Sampled workload has no comparable verified simulator result")
    cdf,objects=active_symbols(probe,count)
    used=objects["libpaise_study.so"]
    out=dict(status="passed",device_receipt_equal=True,scope="B1 C128 K256, three tails, exact native baseline",
             sample_period_cpu_us=period,samples=count,native_samples=used,native_sample_fraction=used/count,
             wall_seconds_to_profile_and_symbolize=monotonic()-started,objects=dict(objects),
             hot_functions=[dict(object=obj,symbol=sym,samples_hits=hits,fraction=hits/count)
                            for (obj,sym),hits in cdf.most_common(30)])
    with (HERE/"native-hotspots.json").open("x") as w:
        json.dump(out,w,indent=2)
        w.write("\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()

