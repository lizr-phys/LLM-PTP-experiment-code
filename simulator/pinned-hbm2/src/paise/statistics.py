"""Ordered exclusive intervals; nested PIM I/O bytes never add time twice."""
from collections import Counter
import csv,json
from pathlib import Path

class Statistics:
    def __init__(self,backend):
        self.backend=backend;self.events=[];self.phase="prefill";self.token=-1;self.start=None;self.end=None
    def record(self,name,category,layer,start,end,**data):
        if end<start:raise ValueError("Negative simulated duration")
        event=dict(index=len(self.events),phase=self.phase,token=self.token,layer=layer,
                   name=name,category=category,start_tick=int(start),end_tick=int(end),
                   duration_ticks=int(end-start),**data)
        self.events.append(event)
        return event
    def gpu(self,name,category,layer,cost,ideal=False):
        start=self.backend.now()
        self.backend.elapse(0 if ideal else cost.upper_ticks)
        return self.record(name,category,layer,start,self.backend.now(),
                           **cost.as_dict(),idealized=ideal)
    def components(self):
        result={}
        for event in self.events:
            key=(event["phase"],event["category"])
            row=result.setdefault(key,dict(phase=key[0],category=key[1],calls=0,
                 duration_ticks=0,read_bytes=0,write_bytes=0))
            row["calls"]+=1
            for field in ("duration_ticks","read_bytes","write_bytes"):row[field]+=event.get(field,0)
        return list(result.values())
    def finish(self,out):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        decode=[e for e in self.events if e["phase"]=="decode"]
        actual=self.end-self.start
        cursor=self.start
        for event in decode:
            if event["start_tick"]!=cursor:
                raise RuntimeError("Decode intervals have a gap or overlap")
            cursor=event["end_tick"]
        if cursor!=self.end:raise RuntimeError("Decode interval boundary mismatch")
        total=sum(e["duration_ticks"] for e in decode)
        if actual!=total:raise RuntimeError(f"Missing/double-counted intervals: E2E {actual}, records {total}")
        fields=sorted({k for e in self.events for k in e})
        with (out/"operators.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(self.events)
        parts=self.components()
        with (out/"components.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(parts[0]));w.writeheader();w.writerows(parts)
        tokens=[]
        for token in sorted({e["token"] for e in decode}):
            es=[e for e in decode if e["token"]==token]
            tokens.append(dict(token=token,start_tick=min(e["start_tick"] for e in es),
                               end_tick=max(e["end_tick"] for e in es),
                               duration_ticks=sum(e["duration_ticks"] for e in es),
                               dla_ticks=sum(e["duration_ticks"] for e in es if e["category"]=="dla")))
        with (out/"tokens.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(tokens[0]));w.writeheader();w.writerows(tokens)
        return dict(start_tick=self.start,end_tick=self.end,simulated_ticks=actual,
                    simulated_seconds=actual/self.backend.hw.tick_hz,tick_hz=self.backend.hw.tick_hz,
                    exclusive_intervals_sum_ticks=total,
                    components=parts,tokens=tokens,overlap_policy="serialized device kernels")
