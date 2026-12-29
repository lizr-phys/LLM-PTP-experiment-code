"""Six contiguous time blocks and delete-one-block summaries, no i.i.d. assumption."""
import csv,gzip
from collections import defaultdict
from share import save,read,D,Z
from traffic import source,SOURCES,MS,US,HZ
from collect import G,L
def aggregate(records):
    a=sum(r[1] for r in records);b=sum(r[2] for r in records)
    return dict(requests=len(records),resident=sum(r[3] for r in records),contended=sum(r[4] for r in records),switches=sum(r[5] for r in records),
                mean_saved_us=(a-b)/len(records)/US,decode_reduction_pct=100*(a-b)/a)
def main():
    rows=[];loo=[]
    for model in (G,L):
        combined=[]
        for tag in SOURCES:
            entries,stop=source(tag);IDs={r.rid:r for r in entries}
            with gzip.open(Z/'results/requests'/f'primary-{model}-{tag}.csv.gz','rt') as f:
                for x in csv.DictReader(f):
                    req=IDs[int(x['rid'])]
                    assert (int(x['context']),int(x['original_output']),int(x['steps']))==(req.c,req.out,req.r)
                    grp=min(5,6*req.t//stop)
                    combined.append((grp,int(x['decode0']),int(x['decode1']),int(x['on_pim'])+int(x['switched'])>0,int(x['extra1'])>0,int(x['switched'])>0))
        for j in range(6):
            include=aggregate([r for r in combined if r[0]==j])
            omit=aggregate([r for r in combined if r[0]!=j])
            assert include['requests']+omit['requests']==len(combined)
            rows.append(dict(model=model,block=j+1,start_s=stop*j/6/HZ,end_s=stop*(j+1)/6/HZ,**include))
            loo.append(dict(model=model,omitted=j+1,**omit))
    save('blocks.csv',rows);save('leave-block-out.csv',loo)
    for m in (G,L):
        nums=[z['decode_reduction_pct'] for z in loo if z['model']==m]
        print(m,'delete one block range (%)',min(nums),max(nums))
if __name__=='__main__':main()
