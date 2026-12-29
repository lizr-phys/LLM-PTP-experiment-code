"""Post hoc check: use all four native trajectories for the six resident batches.
Recalculate queueing and check the actual transfer slots against the same finite event stream.
No hardware cost or feedback state is interpolated past a contention event.
"""
from statistics import mean
from pathlib import Path
import gzip,csv
import numpy as np
from verify_pair import run,rows
from share import read,save,allocate,Z,D
from traffic import MS,US,SOURCES,exports,Link,mix,service
from collect import G,BUCKETS,BS,R

def unpack(arm):
    m,r,placement,record,sums,logits,history,_,budget=arm
    start=r['timing']['start_tick']
    packets=[]
    for e in rows(R/record['label']/'operators.csv'):
        if e['phase']=='decode' and e['name']=='as.link_return':
            tick=int(e['start_tick'])-start
            cost=int(e['duration_ticks'])
            assert cost==service(int(e['read_bytes']))
            packets.append((tick,cost))
    assert len(packets)==384 and record['pim_checks']==384 and record['GPU_calls']==0
    return start,[sum(sums[j] for j in range(t+1)) for t in range(32)],packets

def merge(tag,a,b,arm):
    prefix,steps,packets=unpack(arm)
    path='primary' if a else 'dla'
    with gzip.open(R/'requests'/f'{path}-{G}-{tag}.csv.gz','rt') as f:
        baseline={int(x['rid']):x for x in csv.DictReader(f)}
    lane=Link(exports(tag,18432,1))
    t=0;out=[];affected=[]
    for j,z in enumerate(mix(tag,BUCKETS[G],BS[G],10)):
        begin=max(t,z.release)
        resident=(z.n,z.bucket)==(2,896)
        if resident:
            lane.advance(begin+prefix)
            for offset,cost in packets[:12*z.r]:
                extra,n=lane.send(begin+prefix+offset,cost)
                assert not extra and not n,('native packet would meet a peer',tag,a,b,j)
        t=begin
        for x in z.reqs:
            v=baseline[x.rid]
            assert int(v['batch'])==j and (int(v['on_pim'])>0)==resident
            if resident:
                dt=steps[x.r-1];setup=prefix
                affected.append(dict(trace=tag,A=a,B=b,batch=j,rid=x.rid,steps=x.r,
                    prefix_ticks=prefix,begin_tick=begin,decode_ticks=dt,
                    replay_ticks=v['decode'+str(b)],extra_link_ticks=0))
            else:
                dt=int(v['decode0']);setup=int(v['prefix'])
                assert dt==int(v['decode1'])
            done=begin+setup+dt
            out.append(dict(decode=dt,service=dt+setup,arrival=done-x.t))
            t=max(t,done)
        lane.advance(t)
    lane.check()
    assert len(baseline)==len(out)
    return out,affected
def main():
    cells=[];summaries=[];paths=[];raw=[];details=[]
    arms={(a,b):run(896,0,8,'B'+str(b),'' if a else '-DLA') for a in range(2) for b in range(2)}
    ref=arms[1,0]
    checks=read(D/'resident-batches.csv')
    assert len(checks)==6 and all(v['busy_target_admissible']=='False' for v in checks)
    for (a,b),arm in arms.items():
        m,r,p,row,_,logits,*_=arm
        assert m.get('frontend','atu_forward')==('atu_forward' if a else 'dla')
        assert r['input_tokens']==ref[1]['input_tokens'] and m['weight_sha']==ref[0]['weight_sha']
        assert p==ref[2] and m['profile']==ref[0]['profile']
        assert r['prefill_ticks']==ref[1]['prefill_ticks'] and r['init_ticks']==ref[1]['init_ticks']
        assert np.array_equal(logits,arms[a,0][5])
        raw.append(dict(**row,A=a,B=b,identical_vs_ATU_B0=bool(np.array_equal(logits,ref[5])),
                        equal_top1_vs_ATU_B0=int((logits.argmax(2)==ref[5].argmax(2)).sum())))
        pool=[]
        for tag in [*SOURCES,'pooled']:
            if tag=='pooled':data=pool
            else:
                data,d=merge(tag,a,b,arm)
                assert len(d)==2*sum(x['trace']==tag for x in checks)
                details.extend(d);pool.extend(data)
            for c in [0,1]:
                cells.append(dict(trace=tag,arm=f'ABC{a}{b}{c}',requests=len(data),
                    **{k+'_ms':mean(x[k] for x in data)/MS for k in ['decode','service','arrival']}))
    assert len(details)==48
    errors=[]
    for a,b in arms:
        paired=[(int(x['decode_ticks']),int(x['replay_ticks'])) for x in details if (x['A'],x['B'])==(a,b)]
        assert len(paired)==12
        delta=[100*abs(u-v)/u for u,v in paired]
        errors.append(dict(A=a,B=b,requests=len(paired),native_mean_ms=mean(u for u,v in paired)/MS,
                    replay_mean_ms=mean(v for u,v in paired)/MS,MAPE_pct=mean(delta),max_APE_pct=max(delta),
                    mean_signed_error_us=mean(v-u for u,v in paired)/US))
    save('hybrid-errors.csv',errors)
    for tag in [*SOURCES,'pooled']:
        for boundary in ['decode','service','arrival']:
            t={r['arm'][3:]:r[boundary+'_ms'] for r in cells if r['trace']==tag}
            values,order=allocate(t)
            summaries.extend(dict(trace=tag,boundary=boundary,**v) for v in values)
            paths.extend(dict(trace=tag,boundary=boundary,**v) for v in order)
            if tag=='pooled' and boundary=='decode':
                c=read(D/'pair-check.csv')[1]
                for key,m in (('100','off'),('110','on')):
                    assert abs(t[key]-float(c['mean_'+m+'_ms']))<1e-10
                print(tag,'speedup shares',t['000']/t['111'],[x['share_pct'] for x in values[3:]])
    save('hybrid-arms.csv',raw);save('hybrid-cells.csv',cells)
    save('hybrid-support.csv',details);save('hybrid-shares.csv',summaries);save('hybrid-orderings.csv',paths)
    print('All 4 native trajectories checked. 6 resident batches, 0 contended calls in the paired trace.')
if __name__=='__main__':main()
