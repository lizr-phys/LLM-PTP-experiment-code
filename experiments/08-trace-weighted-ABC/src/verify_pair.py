"""Independent event-level checks of the supported GPT-2 shape in the matched trace workload."""
import json, csv, hashlib, math, statistics, sys, subprocess
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
Q=Path(__file__).resolve().parents[1]
D=Q/'analysis'; T=Q.parents[1]
R=Q/'results';OLD=Q.parent/'b-boundary-20261215'/'results'
MS=1200000000
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(n,r):
    with (D/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(r[0]),lineterminator='\n')
        w.writeheader();w.writerows(r)
def near(x,y):assert math.isclose(float(x),float(y),abs_tol=1.e-5,rel_tol=1.e-12),(x,y)
def pct(old,new):return 100*(old-new)/old
def cal(c,p,n):
    a=read(p/'summary.json')
    rr=[v for v in rows(p/'native.csv') if v['operator']=='AS'][:n]
    assert len(rr)==n and a['batch']==2 and a['context']==c and a['capacity']==1024 and a['numerical_checks']==2*a['samples']
    def val(field):return round(statistics.median(int(v[field]) for v in rr))
    P=val('pim_ticks')+val('kv_mirror_ticks');G=val('gpu_ticks')
    setup=a['initialization']['AS']['transfer']+read(OLD/f'pack-2-{c}-1024.json')['ticks']
    u=12*((1024-c)*(G-P)-setup)
    return dict(c=c,seed=a['seed'],samples=n,gpu=G,predicted=P,setup=setup,score=u,starts='PIM' if u>0 else 'GPU',
                threshold=1+u/P if u>0 else '',pct_to_zero=100*u/(12*(1024-c)*P))
def prior(c):return cal(c,OLD/f'p2-{c}-1024-62024/b2-c{c}-k1024',2)
def run(c,peers,gb,arm,suffix=""):
    label=f'c{c}-x{peers}-v{gb}-{arm}'+suffix
    p=R/label
    assert int((Q/'logs'/(label+'.exit')).read_text())==0
    m=read(p/'manifest.json');r=read(p/'end.json');place=read(p/'placement.json')
    for k,v in m['dependencies'].items():assert sha(T/k)==v,k
    assert (m['b'],m['steps'],m['c'],m['seed'],m['calibration_seed'],m['smoothing'],m['window'],m['arrival_ms'],m['tick_hz'])==(2,32,c,88731,62024,.8,8,2,MS*1000)
    assert m['peers']==peers and m['bg_gib']==(gb if peers else 0) and m['method']==('static' if arm=='B0' else 'algorithm1_subtract')
    z=prior(c)
    assert z['score']>0 and z['score']==place['coefficients'][0]['incentive_ticks']
    near(z['threshold'],r['eta_threshold'])
    assert place['horizon']==1024-c and len(place['plan'])==12
    assert all(x=={'attention_scores':'pim','attention_values':'gpu'} for x in place['plan'].values())
    ref=R/f'gpu-2-{c}-88731'
    gpu=read(ref/'end.json')
    assert sha(ref/'prefix.npz')==gpu['prefix_hash'] and gpu['weights']==m['weight_sha']
    with np.load(ref/'prefix.npz',allow_pickle=False) as data:first=data['prompt'][:,-1].tolist()
    assert r['input_tokens']==[first]+gpu['tokens'][:31]
    assert len(r['workload'])==32 and all(i['layer_count']==12 and i['context_length']==c+j for j,i in enumerate(r['workload']))
    t=r['timing'];end=t['end_tick'];start=t['start_tick'];pref=r['prefill_ticks'];dec=t['simulated_ticks']
    assert pref==gpu['prefix_ticks'] and start==pref+r['init_ticks'] and end-start==dec
    logits=np.load(p/'logits.npy',allow_pickle=False)
    assert sha(p/'logits.npy')==r['logits_sha256'] and logits.shape==(32,2,50257)
    assert np.isfinite(logits).all() and logits.argmax(axis=2).tolist()==r['tokens']
    ops=rows(p/'operators.csv'); sums=Counter();budget=Counter();costs=defaultdict(Counter)
    cursor=0; times=[]; drops=[]
    for a in ops:
        duration=int(a['duration_ticks'])
        assert int(a['start_tick'])==cursor and duration>=0
        cursor+=duration
        assert int(a['end_tick'])==cursor
        if a['phase']!='decode':continue
        j=int(a['token']); l=int(a['layer'])
        sums[j]+=duration;budget[a['category']]+=duration;costs[j,l][a['name']]+=duration
        if a['name']=='as.link_return':times.append((j,l,duration,int(a['read_bytes'])))
    assert cursor==end and sum(sums.values())==dec==sum(budget.values()) and len(sums)==32
    assert [sums[i] for i in range(32)]==[int(v['duration_ticks']) for v in rows(p/'tokens.csv')]
    checks=0;gpu_calls=[];devices=[];milestones=[]
    hist=rows(p/'feedback.csv') if arm=='B1' else []
    assert len(hist)==(384 if arm=='B1' else 0)
    for l in range(12):
        eta=1.;ratios=[];assignments=[];updates=0
        for j in range(32):
            cost=costs[j,l]
            assert cost['kv.k.write']>0 and cost['attention_values']>0
            onpim=cost['as.kernel']>0
            assert onpim != (cost['attention_scores']>0)
            checks+=onpim
            if not onpim:gpu_calls.append(j+1)
            if arm=='B0':
                assert onpim
                continue
            v=hist[12*j+l]
            assert (int(v['token']),int(v['layer']),int(v['context']))==(j,l,c+j)
            P=z['predicted'];U=z['score']
            assert int(v['predicted_pim_ticks'])==P and float(v['static_incentive_ticks'])==U
            score=U-P*(eta-1)
            near(eta,v['eta_before']);near(score,v['corrected_incentive_ticks'])
            assert (score>0)==onpim==(v['resource']=='pim')
            mirror=sum(x for k,x in cost.items() if k.startswith('kv.k.'))
            assert int(v['resident_mirror_ticks'])==mirror
            if onpim:
                observed=mirror+sum(x for k,x in cost.items() if k.startswith('as.'))
                assert int(v['observed_pim_ticks'])==observed
                ratios.append(observed/P)
                if len(ratios)>=8:
                    updates+=1
                    eta=.8*eta+.2*sum(ratios[-8:])/8
            else:assert v['observed_pim_ticks']==''
            near(eta,v['eta_after'])
            assert updates==int(v['updates']) and len(ratios)==int(v['samples'])
            assignments.append(v['resource'])
        if arm=='B1':
            assert assignments==sorted(assignments,reverse=True)
            milestones.append(dict(context=c,peers=peers,gib=m['bg_gib'],layer=l,updates=updates,first_GPU=assignments.index('gpu')+1 if 'gpu' in assignments else '',GPU_calls=assignments.count('gpu'),last_eta=eta,threshold=z['threshold']))
    assert checks==r['checked_PIM']==len(times)
    assert checks+len(gpu_calls)==384
    bus=r['ledger'];trans=rows(p/'transfers.csv')
    assert bus['start_tick']==start+2*MS
    initial=math.ceil((gb*2**30/max(1,peers))*1.2e12/(512e9*1000))*1000*peers
    assert initial==bus['peer_initial_ticks']
    assert bus['foreground_contention_ticks']==budget['link_contention']==sum(int(e['extra_ticks']) for e in trans)
    assert bus['charged_native_ticks']+r['before']==sum(t[2] for t in times)
    assert bus['peer_service_during_foreground_ticks']+bus['peer_service_outside_foreground_ticks']+bus['peer_remaining_ticks']==initial
    assert end-bus['start_tick']==bus['charged_native_ticks']+initial-bus['peer_remaining_ticks']+bus['link_idle_ticks']
    for v in trans:
        assert int(v['native_ticks'])==math.ceil(int(v['bytes'])*1.2e12/(512e9*1000))*1000
        assert int(v['extra_ticks'])==min(int(v['peer_ticks_before']),peers*int(v['native_ticks']))
        assert int(v['completion_tick'])-int(v['arrival_tick'])==int(v['extra_ticks'])+int(v['native_ticks'])
    rec=dict(label=label,prefill_ms=pref/MS,init_ms=r['init_ticks']/MS,decode_ms=dec/MS,request_ms=end/MS,extra_link_ms=budget['link_contention']/MS,
        scheduler_us=1000*budget['scheduler']/MS,remaining_ms=bus['peer_remaining_ticks']/MS,joint_finish_ms=(end+bus['peer_remaining_ticks'])/MS,
        first_GPU=min(gpu_calls,default=''),GPU_calls=len(gpu_calls),pim_checks=checks,eta=z['threshold'],top1_equal_GPU=int((np.array(r['tokens'])==np.array(gpu['tokens'][:32])).sum()))
    return m,r,place,rec,sums,logits,hist,milestones,budget


def audit():
    import gzip
    a,b=[run(896,0,8,'B'+str(j)) for j in (0,1)]
    for k in a[0]:
        if k not in ('started','label','method','arm','argv'):assert a[0][k]==b[0][k],k
    assert a[2]==b[2] and a[1]['input_tokens']==b[1]['input_tokens']
    assert a[1]['prefill_ticks']==b[1]['prefill_ticks'] and a[1]['init_ticks']==b[1]['init_ticks']
    assert a[3]['pim_checks']==b[3]['pim_checks']==384 and b[3]['GPU_calls']==0
    assert np.array_equal(a[5],b[5])
    write('pair-arms',[a[3],b[3]])
    records=[];reqs=[];coverage=[]
    for tag in ('code','conv'):
        with gzip.open(R/'requests'/f'primary-gpt2_small-{tag}.csv.gz','rt') as f:
            sample=list(csv.DictReader(f))
        coverage.extend(sample)
        for v in sample:
            if int(v['on_pim'])+int(v['switched'])==0:
                assert int(v['decode0'])==int(v['decode1'])
                continue
            assert int(v['b'])==2 and int(v['c'])==896
            assert int(v['extra0'])==int(v['extra1'])==0
            t=int(v['steps'])
            x,y=(sum(arm[4][j] for j in range(t)) for arm in (a,b))
            reqs.append(dict(trace=tag,id=v['rid'],steps=t,native_off=x/MS,native_on=y/MS,
                replay_off=int(v['decode0'])/MS,replay_on=int(v['decode1'])/MS,native_saving_us=(x-y)*1e3/MS,
                replay_saving_us=(int(v['decode0'])-int(v['decode1']))*1e3/MS))
    assert len(reqs)==12
    write('pair-support.csv',reqs)
    for j in range(32):
        x,y=(sum(arm[4][k] for k in range(j+1)) for arm in (a,b))
        records.append(dict(steps=j+1,off_ms=x/MS,on_ms=y/MS,saving_us=(x-y)*1e3/MS,saving_pct=pct(x,y)))
    write('pair-prefix.csv',records)
    gpu0=sum(int(v['decode0']) for v in coverage if not int(v['on_pim']))/MS
    n=len(coverage)
    data=[]
    for label in ('replay','native'):
        off=sum(v[label+'_off'] for v in reqs);on=sum(v[label+'_on'] for v in reqs)
        data.append(dict(source=label,eligible=len(reqs),n=n,mean_off_ms=(gpu0+off)/n,mean_on_ms=(gpu0+on)/n,
            mean_saved_us=(off-on)*1000/n,eligible_saved_us=(off-on)*1000/len(reqs),reduction_pct=pct(gpu0+off,gpu0+on),
            full_support_off_ms=off,full_support_on_ms=on))
    write('pair-check',data)
    print('native confirmed all PIM, B never switched, comparisons',data)
if __name__=='__main__':audit()
