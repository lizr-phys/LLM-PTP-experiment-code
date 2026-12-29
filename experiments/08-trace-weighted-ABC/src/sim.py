"""Whole-decoder event replay. Aggregate service for a random eligible request, not a random shape."""
from traffic import *
from share import read
from collect import G,L,BUCKETS,BS,R,js,dump
from paise.r2c2_feedback import EMAFeedback
from paise.feedback_rule_study import feedback_score
from types import SimpleNamespace
import gzip,json
from statistics import mean

def path(z,r,online,fixed=False,link=None,origin=0):
    """Advance all decoder layers, charge the trigger and sample only completed PIM calls."""
    states=[EMAFeedback(.8,8) for _ in range(z.layers)] if online and z.as_layers else []
    t=origin
    reroute=extra=contended=peak=pim=overhead=paid=0;trace=[]
    for step in range(r):
        gpu,val,sf,ret,red=z.terms[step]
        if fixed:ret,red=z.terms[0][-2:]
        t+=z.first
        for layer in range(z.layers):
            t+=z.pre+z.mirror
            if not z.as_layers:
                t+=gpu
            else:
                on_pim=True
                if online:
                    state=states[layer]
                    decision=feedback_score('algorithm1_subtract',z.score,z.forecast,z.prior_gpu,state.eta)
                    t+=z.select;overhead+=z.select
                    on_pim=decision>0
                if on_pim:
                    t+=z.before_return
                    wait,n=link.send(t,ret) if link is not None else (0,0)
                    t+=ret+wait+red
                    paid+=ret;extra+=wait;contended+=int(wait>0);peak=max(peak,n);pim+=1
                    if online:
                        state.observe(z.before_return+ret+wait+red+z.mirror,z.forecast)
                        t+=z.sample;overhead+=z.sample
                else:
                    reroute+=1;t+=gpu
            t+=sf+val+z.post
        t+=z.last
        assert pim+reroute==z.as_layers*(step+1)
        trace.append((t-origin,reroute,extra,contended,peak,pim,overhead,paid))
    return trace
class Machine:
    def __init__(self,z,events,online,fixed):
        self.z=z;self.link=Link(events);self.online=online;self.fixed=fixed;self.ready=0
    def execute(self,a,r):
        z=self.z[a.n,a.bucket]
        mark=max(self.ready,a.release)
        start=mark+z.prompt+z.setup
        engine=self.link;engine.advance(start)
        free=z.paths[self.online,self.fixed]
        dt=free[r-1][0]
        if not z.as_layers or (not engine.q and (engine.i==len(engine.events) or engine.events[engine.i][0]>=start+dt)):
            data=free
            engine.fg+=data[r-1][7];engine.calls+=data[r-1][5]
        else:
            data=path(z,r,self.online,self.fixed,engine,start)
        self.ready=start+data[r-1][0]
        engine.advance(self.ready)
        return mark-a.release,z.prompt+z.setup,data
def tapes():
    tables={}
    for data in js(R/'timing.json').values():
        a=SimpleNamespace(**data)
        assert a.as_layers in (0,a.layers) and a.av_layers==0
        a.paths={}
        for online in (0,1):
            for fixed in (False,True):
                plan=path(a,32 if fixed else len(a.terms),online,fixed)
                if fixed:assert plan[31][0]==(a.online32 if online else a.base32),(a.c,a.b,online,plan[31][0],a.online32,a.base32)
                a.paths[online,fixed]=plan
        tables.setdefault(a.model,{})[a.b,a.c]=a
    return tables
def run_case(m,table,tag,wait,scale,horizon,fixed):
    bids=mix(tag,BUCKETS[m],BS[m],wait)
    size=next(iter(table.values())).k_bytes_per_token
    events=exports(tag,size,scale)
    cases=[Machine(table,events,i,fixed) for i in (0,1)]
    items=[];bybatch=[];budget=[];capped=0
    for j,a in enumerate(bids):
        target=[x.r if horizon==32 else x.out for x in a.reqs]
        limit=1024-a.bucket+1
        r=min(max(target),limit)
        x,y=[p.execute(a,r) for p in cases]
        assert x[1]==y[1]
        base,live=x[2][r-1],y[2][r-1]
        bybatch.append(dict(b=a.n,c=a.bucket,r=r,requests=a.n,initial_AS=table[a.n,a.bucket].as_layers,
            switched=live[1],contended=live[3],peak=live[4],pim=live[5],decision_calls=live[1]+live[5],
            sched=live[6],idle_calls=base[5],d0=base[0],d1=live[0],wait0=base[2],wait1=live[2]))
        for req,tokens in zip(a.reqs,target):
            if tokens>limit:
                capped+=1
                continue
            s0,s1=x[2][tokens-1],y[2][tokens-1]
            w=a.release-req.t
            items.append(dict(rid=req.rid,batch=j,b=a.n,c=a.bucket,context=req.c,original_output=req.out,steps=tokens,
                batch_wait=w,queue0=x[0],queue1=y[0],prefix=x[1],decode0=s0[0],decode1=s1[0],
                service0=x[1]+s0[0],service1=y[1]+s1[0],arrival0=w+x[0]+x[1]+s0[0],arrival1=w+y[0]+y[1]+s1[0],
                switched=s1[1],extra0=s0[2],extra1=s1[2],peak=s1[4],on_pim=s1[5],overhead=s1[6]))
    for i,p in enumerate(cases):
        link=p.link;link.advance(max(p.ready,source(tag)[1]));link.check()
        assert link.i==len(events)
        assert link.calls==sum(y['pim' if i else 'idle_calls'] for y in bybatch)
        assert link.extra==sum(y['wait1' if i else 'wait0'] for y in bybatch)
        assert link.fg>0 or not link.calls
        budget.append(dict(B=i,streams=len(events),peer_offered_ticks=link.offered,peer_served_concurrently=link.extra,
            peer_served_outside=link.idle,remaining=sum(link.q),max_live_streams=link.peak,
            foreground_ticks=link.fg,foreground_packets=link.calls,contended_packets=link.overlaps))
    assert len(items)+capped==sum(i.n for i in bids)
    return items,bybatch,budget,capped

def summary(meta,items,bybatch,capped):
    n=len(items)
    ans=dict(**meta,requests=n,censored=capped,batches=len(bybatch),n_initial_pim_batches=sum(t['initial_AS']>0 for t in bybatch),
        initial_pim_requests=sum(x['on_pim']+x['switched']>0 for x in items),
        switched_requests=sum(x['switched']>0 for x in items),contended_requests=sum(x['extra1']>0 for x in items),
        max_peers=max(x['peak'] for x in items),decision_calls=sum(x['decision_calls'] for x in bybatch),
        switched_calls=sum(x['switched'] for x in bybatch),scheduler_total_us=sum(x['sched'] for x in bybatch)/US,
        batch_wait_ms=mean(v['batch_wait'] for v in items)/MS)
    for metric in ('decode','service','arrival'):
        a=[v[metric+'0'] for v in items];b=[v[metric+'1'] for v in items]
        for measure,calc in [('mean',mean),('p95',lambda v:quant(v,.95)),('p99',lambda v:quant(v,.99))]:
            f=metric+'_'+measure
            lo,hi=calc(a),calc(b)
            ans[f+'_off_ms']=lo/MS;ans[f+'_on_ms']=hi/MS;ans[f+'_reduction_pct']=100*(lo-hi)/lo
        ans[metric+'_saved_us']=sum(x-y for x,y in zip(a,b))/(len(a)*US)
    ans['decode_pct_mean_of_ratios']=mean(100*(v['decode0']-v['decode1'])/v['decode0'] for v in items)
    ans['batch_total_decode_reduction_pct']=100*sum(t['d0']-t['d1'] for t in bybatch)/sum(t['d0'] for t in bybatch)
    return ans
def strata(meta,items,key):
    groups=defaultdict(list)
    for x in items:groups[key(x)].append(x)
    n=len(items)
    w=[]
    for name,g in sorted(groups.items()):
        a=sum(t['decode0'] for t in g);b=sum(t['decode1'] for t in g)
        w.append(dict(**meta,group=name,requests=len(g),p=len(g)/n,decode0_ms=a/len(g)/MS,decode1_ms=b/len(g)/MS,
            saved_us=(a-b)/len(g)/US,weighted_saved_us=(a-b)/n/US,switched=sum(t['switched']>0 for t in g)))
    assert abs(sum(i['p'] for i in w)-1)<1e-10
    assert abs(sum(i['weighted_saved_us'] for i in w)-sum(i['decode0']-i['decode1'] for i in items)/n/US)<1.e-10
    return w
def save_raw(path,items):
    plain=io.StringIO(newline='')
    w=csv.DictWriter(plain,list(items[0]),lineterminator='\n');w.writeheader();w.writerows(items)
    path.write_bytes(gzip.compress(plain.getvalue().encode(),mtime=0))
def main():
    tabs=tapes();outputs=[];budget=[];weights=[];shapes=[]
    schedules=[('primary',10,1,32,False),('no_export',10,0,32,False),('double_bytes',10,2,32,False),
               ('fixed_profile',10,1,32,True),('whole_supported',10,1,0,False),
               ('no_wait',0,1,32,False),('wait50',50,1,32,False)]
    target=R/'requests';target.mkdir(exist_ok=True)
    for m in (G,L):
        for name,wait,scale,horizon,fixed in schedules:
            if m==L and wait!=10:continue
            pooled=[];joints=[];omitted=0
            group=dict(model=m,case=name,timeout_ms=wait,background_scale=scale,horizon=horizon or 'EOS')
            for tag in SOURCES:
                meta=dict(**group,trace=tag)
                items,bybatch,info,capped=run_case(m,tabs[m],tag,wait,scale,horizon,fixed)
                if name in ('primary','whole_supported'):
                    save_raw(target/f'{name}-{m}-{tag}.csv.gz',items)
                budget.extend(dict(**meta,**v) for v in info)
                z=summary(meta,items,bybatch,capped);outputs.append(z)
                print(m,name,tag,len(items),capped,z['max_peers'],z['initial_pim_requests'],z['switched_requests'],z['decode_mean_reduction_pct'],flush=True)
                if name=='primary':
                    shapes.extend(strata(meta,items,lambda x:f"b{x['b']}-c{x['c']}"))
                    weights.extend(strata(meta,items,lambda x:'GPU from start' if x['on_pim']+x['switched']==0 else f"resident, peak {x['peak']}"))
                pooled.extend(items);joints.extend(bybatch);omitted+=capped
            meta=dict(**group,trace='pooled')
            outputs.append(summary(meta,pooled,joints,omitted))
            if name=='primary':
                weights.extend(strata(meta,pooled,lambda x:'GPU from start' if x['on_pim']+x['switched']==0 else f"resident, peak {x['peak']}"))
    save('expectation.csv',outputs);save('link-budget.csv',budget);save('weights.csv',weights);save('shape-weights.csv',shapes)
    print('event replay passed',len(outputs),'summaries',len(budget),'ledgers')
if __name__=='__main__':main()
