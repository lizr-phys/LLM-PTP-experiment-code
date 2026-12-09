"""Reproduce a small production-shape motivation check from the Azure trace."""
import argparse
from collections import deque
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen


RAW="https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_"
TRACES=("code","conv")
MAX_BYTES=2_000_000
SHAPES=(("gpt2_b16_c480",448,512,16,1024),("llama2_b8_c1024",960,1088,8,4096))


def cohorts(subset,batch,window):
    queue=deque()
    groups=[]
    misses=0
    for row in subset:
        time,context,completion=row
        while queue and time-queue[0][0]>window:
            queue.popleft()
            misses+=1
        queue.append(row)
        if len(queue)==batch:
            groups.append([queue.popleft() for _ in range(batch)])
    return groups,misses+len(queue)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    opts=ap.parse_args()
    sources=[]
    rows=[]
    for dataset in TRACES:
        url=RAW+dataset+".csv"
        with urlopen(url,timeout=15) as stream:
            raw=stream.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise ValueError("Unexpected source trace size")
        reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        triplets=sorted((datetime.fromisoformat(r["TIMESTAMP"].strip()).timestamp(),
                         int(r["ContextTokens"]),int(r["GeneratedTokens"])) for r in reader)
        complete=[(t,c,r) for t,c,r in triplets if c>0 and r>0]
        sources.append(dict(source=dataset,url=url,sha256=hashlib.sha256(raw).hexdigest(),
                            bytes=len(raw),invocations=len(triplets),positive_work=len(complete)))
        for name,lo,hi,b,size in SHAPES:
            # The lane is assigned by prompt length. Actual completion length
            # is used only afterwards to check the usable common horizon.
            eligible=[row for row in complete if lo<=row[1]<=hi]
            for window in (.25,1.,5.,10.):
                batches,misses=cohorts(eligible,b,window)
                for horizon in (32,64,100):
                    usable=sum(all(r>=horizon and c+horizon-1<=size for t,c,r in group)
                               for group in batches)
                    rows.append(dict(trace=dataset,shape=name,min_context=lo,max_context=hi,batch=b,
                                     trace_requests=len(complete),eligible_requests=len(eligible),
                                     max_batch_wait_s=window,groups=len(batches),expired_requests=misses,
                                     matched_horizon=horizon,groups_covering_horizon=usable,
                                     requests_with_horizon=sum(r>=horizon and c+horizon-1<=size
                                                                for t,c,r in eligible)))
    opts.output.mkdir(parents=True,exist_ok=False)
    with (opts.output/"shape-counts.csv").open("x",newline="") as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (opts.output/"source.json").write_text(json.dumps(dict(sources=sources,
        scope="Arrival and token counts only; cohort thought experiment, no claims about real batch membership or speed"),
        indent=2)+"\n")
    for row in rows:
        if row["max_batch_wait_s"] in (1.,10.) and row["matched_horizon"]==32:
            print(row["trace"],row["shape"],row["eligible_requests"],row["max_batch_wait_s"],
                  row["groups"],row["groups_covering_horizon"])


if __name__=="__main__":
    main()
