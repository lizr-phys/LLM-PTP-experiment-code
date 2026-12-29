"""Empirical request mix, finite background releases, and a conservative return link."""
from receive import SOURCES, raw
import csv,io,datetime,math,hashlib,itertools,sys
from dataclasses import dataclass
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from share import save,D,Z
HZ=1200000000000;MS=HZ//1000;US=HZ//1000000
CLOCK=1000
def ceildiv(a,b):return -(-a//b)
def service(nbytes):return ceildiv(nbytes*3,1280)*CLOCK # 512 GB/s, 1.2 GHz link
def quant(v,q):return sorted(v)[math.ceil(len(v)*q)-1]
def qtick(z):return quant(z,.99)/MS
@dataclass(frozen=True)
class Req:
    rid:int
    t:int
    c:int
    out:int
    @property
    def r(self):return min(32,self.out)
@dataclass(frozen=True)
class Batch:
    release:int
    bucket:int
    reqs:tuple
    @property
    def n(self):return len(self.reqs)
    @property
    def r(self):return max(x.r for x in self.reqs)
def timestamp(s):
    a,b=s.strip().split('.')
    dt=datetime.datetime.fromisoformat(a)
    assert len(b)<=7 and b.isdigit()
    return ((dt-datetime.datetime(2023,11,16)).seconds*10**7+int(b.ljust(7,'0')))*120000 if dt.date()==datetime.date(2023,11,16) else -1
@lru_cache(None)
def records(tag):
    item=csv.DictReader(io.StringIO(raw(tag).decode('utf-8-sig')))
    assert item.fieldnames==['TIMESTAMP','ContextTokens','GeneratedTokens']
    data=sorted([Req(i,timestamp(v['TIMESTAMP']),int(v['ContextTokens']),int(v['GeneratedTokens'])) for i,v in enumerate(item)],key=lambda x:(x.t,x.rid))
    assert len(data)==SOURCES[tag][1] and all(min(x.c,x.out)>0 and x.t>=0 for x in data)
    return data
@lru_cache(None)
def source(tag):
    sets=[records(k) for k in SOURCES]
    lo=max(d[0].t for d in sets);hi=min(d[-1].t for d in sets)
    assert hi>lo
    return [Req(x.rid,x.t-lo,x.c,x.out) for x in records(tag) if lo<=x.t<=hi],hi-lo
@lru_cache(None)
def mix(tag,buckets,sizes,timeout):
    """Online length bins. Membership and release depend only on arrivals and inputs."""
    limit=timeout*MS
    batches=[];qs={k:[] for k in buckets}
    rows,stop=source(tag)
    def flush(q,c,t):
        while q:
            n=max(n for n in sizes if n<=len(q))
            batches.append(Batch(t,c,tuple(q[:n])))
            del q[:n]
    for x in rows:
        if x.c>buckets[-1]:continue
        c=next(z for z in buckets if x.c<=z);q=qs[c]
        if q and x.t>q[0].t+limit:flush(q,c,q[0].t+limit)
        q.append(x)
        if len(q)==max(sizes):flush(q,c,x.t)
    for c,q in qs.items():
        if q:flush(q,c,q[0].t+limit)
    batches.sort(key=lambda v:(v.release,v.reqs[0].rid))
    assert sorted(x.rid for b in batches for x in b.reqs)==sorted(x.rid for x in rows if x.c<=buckets[-1])
    assert all(b.n in sizes and b.bucket+31<=1024 and all(x.c<=b.bucket and 0<=b.release-x.t<=limit for x in b.reqs) for b in batches)
    return batches
def other(tag):return 'conv' if tag=='code' else 'code'
@lru_cache(None)
def exports(tag,bytes_per_token,factor=1):
    """An independent co-tenant is assumed to return its K image on each eligible arrival."""
    assert factor in (0,1,2)
    if factor==0:return ()
    return tuple((x.t,service(x.c*bytes_per_token*factor)) for x in source(other(tag))[0] if x.c<=1024)
class Link:
    """Equal service of a foreground packet and finite peers. A packet in flight is atomic.
    During idle segments, integer-tick remainders go to the oldest peers. No retired work is reused.
    """
    def __init__(self,events):
        self.events=events;self.i=0;self.t=0;self.q=[]
        self.offered=self.idle=self.extra=self.fg=self.peak=self.calls=self.overlaps=0
    def clone(self):
        z=Link(self.events)
        z.__dict__.update(self.__dict__);z.q=self.q.copy()
        return z
    def idle_for(self,d):
        assert d>=0
        while self.q and d:
            m=min(self.q);n=len(self.q)
            f=min(d,m*n)
            amount,rem=divmod(f,n)
            self.q=[w for j,v in enumerate(self.q) if (w:=v-amount-(j<rem))>0]
            self.idle+=f;d-=f
    def add(self):
        n=self.events[self.i][1]
        self.q.append(n);self.offered+=n;self.i+=1
        self.peak=max(self.peak,len(self.q))
    def advance(self,t):
        assert t>=self.t
        while self.i<len(self.events) and self.events[self.i][0]<=t:
            s=self.events[self.i][0]
            assert s>=self.t
            self.idle_for(s-self.t);self.t=s;self.add()
        if self.q:self.idle_for(t-self.t)
        self.t=t
    def send(self,t,native):
        assert native>0
        self.advance(t);num=len(self.q)
        more=0
        if num:
            more=sum(min(x,native) for x in self.q)
            self.q=[x-native for x in self.q if x>native]
            self.overlaps+=1
        self.fg+=native;self.extra+=more;self.calls+=1
        self.t=t+native+more
        while self.i<len(self.events) and self.events[self.i][0]<self.t:self.add()
        return more,num
    def check(self):
        assert self.offered==self.idle+self.extra+sum(self.q)
        assert self.fg+self.extra+self.idle<=self.t
        assert self.offered==sum(x[1] for x in self.events[:self.i])
        assert all(n>0 for n in self.q)
def self_test():
    assert service(345600)==810000
    link=Link([(2,10),(2,17),(6,6),(50,6)])
    assert link.send(2,5)==(10,2)
    assert link.q==[5,12,6] and link.t==17
    link.advance(32);assert link.q==[7,1]
    assert link.send(32,3)==(4,2)
    link.advance(70);link.check();assert not link.q
    link=Link([(0,30),(0,30)])
    assert link.send(0,20)==(40,2);link.advance(80);link.check();assert not link.q
    assert sorted(source('code')[0],key=lambda v:v.t)==source('code')[0]
    # Cross-check the previous equal-stream model at the real 16-stream release.
    from paise.feedback_link_study import SharedReturnLane
    for peers in (0,4,8,16):
        size=8*2**30//max(1,peers)
        orig=SharedReturnLane(HZ,CLOCK,512,peers,size,2*MS)
        ledger=Link([(2*MS,service(size))]*peers)
        t=2*MS
        for j in range(350):
            sz=(896+j//12)*384;t+=33000000+(j%11)
            n=service(sz);more,num=ledger.send(t,n)
            other=orig.serve(t,n,sz)
            assert more==other['extra_ticks'] and ledger.t==other['completion_tick']
            t=ledger.t
        ledger.check()
        assert orig.summary(t)['peer_remaining_ticks']==sum(ledger.q)
    print('PASS link, 1400 packet cross-checks, input hashes, time precision')
if __name__=='__main__':
    self_test()
    from collect import G,L,BS,BUCKETS
    out=[]
    for tag in SOURCES:
        x,stop=source(tag)
        for m in (G,L):
            for wait in ((0,10,50) if m==G else (10,)):
                b=mix(tag,BUCKETS[m],BS[m],wait)
                sizes=Counter(t.n for t in b)
                n=sum(i.n for i in b)
                v=dict(trace=tag,model=m,wait_ms=wait,original=len(records(tag)),overlap_s=stop/HZ,in_overlap=len(x),outside_time=len(records(tag))-len(x),outside_buckets=len(x)-n,
                    target=n,coverage_pct=100*n/len(x),batches=len(b),size1=sizes[1],size2=sizes[2],size4=sizes[4],
                    above32=sum(q.out>32 for t in b for q in t.reqs),observed_steps=sum(q.r for t in b for q in t.reqs),
                    original_tokens_in_population=sum(q.out for t in b for q in t.reqs),
                    background=other(tag),exports=len(exports(tag,18432)))
                out.append(v);print(tag,m,wait,n,sizes)
    save('coverage.csv',out)
