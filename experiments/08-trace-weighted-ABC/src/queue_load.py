"""Post hoc queue sensitivity, holding all releases and external background timestamps fixed."""
from sim import *
from share import read
def stats(group,data):
    n=len(data)
    if not n:return None
    t0=sum(r['d0'] for r in data);t1=sum(r['d1'] for r in data)
    u0=sum(r['a0'] for r in data);u1=sum(r['a1'] for r in data)
    return dict(**group,requests=n,starts_past_window=sum(r['late'] for r in data),
        ends_past_window=sum(r['over'] for r in data),contended=sum(bool(r['extra']) for r in data),
        peak=max(r['peak'] for r in data),switched=sum(bool(r['change']) for r in data),
        queue_off_ms=mean(r['queue'] for r in data)/MS,queue95_off_ms=quant([r['queue'] for r in data],.95)/MS,
        decode_off_ms=t0/n/MS,decode_on_ms=t1/n/MS,decode_saved_us=(t0-t1)/n/US,
        decode_reduction_pct=100*(t0-t1)/t0,arrival_off_ms=u0/n/MS,arrival_on_ms=u1/n/MS,
        arrival_reduction_pct=100*(u0-u1)/u0)
def replay(model,tab,tag,skip):
    bids=mix(tag,BUCKETS[model],BS[model],10)
    events=exports(tag,next(iter(tab.values())).k_bytes_per_token,1)
    cap=source(tag)[1]
    with gzip.open(R/'requests'/f'primary-{model}-{tag}.csv.gz','rt') as f:
        original={int(x['rid']):x for x in csv.DictReader(f)}
    seen=set();out=[]
    for shift in range(skip):
        cases=[Machine(tab,events,j,False) for j in range(2)]
        for a in bids[shift::skip]:
            left,right=[c.execute(a,a.r) for c in cases]
            for req in a.reqs:
                assert req.rid not in seen
                seen.add(req.rid)
                pair=[]
                for j,z in enumerate([left,right]):
                    base=a.release+z[0]+z[1]
                    dec,switch,delay,_,peak=z[2][req.r-1][:5]
                    if skip==1:
                        v=original[req.rid]
                        assert all(int(v[field+str(j)])==w for field,w in [('decode',dec),('queue',z[0]),('arrival',base-req.t+dec),('extra',delay)])
                    pair.append((base,dec,switch,delay,peak))
                out.append(dict(late=any(x[0]>cap for x in pair),over=any(x[0]+x[1]>cap for x in pair),
                     d0=pair[0][1],d1=pair[1][1],queue=left[0],change=pair[1][2],
                     extra=pair[1][3],peak=pair[1][4],a0=sum(pair[0][:2])-req.t,a1=sum(pair[1][:2])-req.t))
        for c in cases:c.link.check()
    assert set(original)==seen
    return out
def main():
    tabs=tapes();data=[]
    for m in (G,L):
        for skip in (1,2,4):
            pool=[]
            for tag in [*SOURCES,'pooled']:
                if tag=='pooled':items=pool
                else:
                    items=replay(m,tabs[m],tag,skip)
                    pool.extend(items)
                for subset,samples in [('all',items),('both_complete_in_window',[x for x in items if not x['over']])]:
                    x=stats(dict(model=m,trace=tag,stride=skip,subset=subset),samples)
                    assert x
                    data.append(x)
                    if tag=='pooled':print(m,skip,subset,x['requests'],x['ends_past_window'],round(x['queue_off_ms'],4),x['contended'],x['switched'],x['decode_reduction_pct'],flush=True)
    save('queue-sensitivity.csv',data)
if __name__=='__main__':main()
