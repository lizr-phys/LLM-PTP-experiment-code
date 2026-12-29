"""Independent event-level checks of full-model B0/B1 and a no-timing calibration sensitivity."""
import json, csv, hashlib, math, statistics, sys, subprocess
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
Q=Path(__file__).resolve().parents[1]
D=Q/'analysis'; T=Q.parents[1]
R=Q/'results'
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
    setup=a['initialization']['AS']['transfer']+read(R/f'pack-2-{c}-1024.json')['ticks']
    u=12*((1024-c)*(G-P)-setup)
    return dict(c=c,seed=a['seed'],samples=n,gpu=G,predicted=P,setup=setup,score=u,starts='PIM' if u>0 else 'GPU',
                threshold=1+u/P if u>0 else '',pct_to_zero=100*u/(12*(1024-c)*P))
def prior(c):return cal(c,R/f'p2-{c}-1024-62024/b2-c{c}-k1024',2)
def counterfactual(c,row,hist):
    # Stop at first divergent assignment. The AS observations beyond it belong to another policy.
    row['matching_prefix_calls']=0
    row['first_divergence']='initial' if row['score']<=0 else ''
    if row['score']<=0:return
    states=[(1.,[]) for l in range(12)]
    for i,r in enumerate(hist):
        layer=i%12
        eta,values=states[layer]
        if (row['score']>row['predicted']*(eta-1))!=(r['resource']=='pim'):
            row['first_divergence']=f'step {i//12+1} layer {layer}'
            break
        row['matching_prefix_calls']+=1
        if r['resource']=='pim':
            values.append(int(r['observed_pim_ticks'])/row['predicted'])
            if len(values)>=8:eta=.8*eta+.2*sum(values[-8:])/8
            states[layer]=(eta,values)
def run(c,peers,gb,arm):
    label=f'c{c}-x{peers}-v{gb}-{arm}'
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
    groups=[]; arms=[];layers=[];per_step=[];sensitivity=[];categories=[];screen=rows(D/'screen.csv')
    assert len(screen)==38 and sum(bool(v['initial_device']) for v in screen)==16
    assert {int(v['context']) for v in screen if v['batch']=='2' and 944<=int(v['context'])<=952 and v['eta'] and 1.5<=float(v['eta'])<=2}=={946,950}
    assert all(int(f.read_text())==0 for f in (Q/'logs').glob('*.exit'))
    for c,peers,gb in [(950,0,8),(950,4,8),(950,8,8),(950,16,8),(946,16,8),(950,16,2)]:
        a,b=[run(c,peers,gb,arm) for arm in ('B0','B1')]
        for k in a[0]:
            if k not in ('started','label','method','arm','argv'):assert a[0][k]==b[0][k],k
        assert a[2]==b[2] and a[1]['input_tokens']==b[1]['input_tokens']
        assert a[1]['prefill_ticks']==b[1]['prefill_ticks'] and a[1]['init_ticks']==b[1]['init_ticks']
        arms.extend((a[3],b[3]));layers.extend(b[7])
        base=dict(context=c,peers=peers,gib=b[0]['bg_gib'])
        fa,ob=a[3],b[3]
        diff=np.abs(a[5].astype(float)-b[5].astype(float))
        raw=read(R/f'gpu-2-{c}-88731'/'end.json')
        gpu=sum(v['duration_ticks'] for v in raw['timing']['tokens'][:32])/MS
        row=dict(**base,threshold=ob['eta'],first_GPU=ob['first_GPU'],GPU_calls=ob['GPU_calls'],B0_ms=fa['decode_ms'],B1_ms=ob['decode_ms'],
                 decode_reduction_pct=pct(fa['decode_ms'],ob['decode_ms']),request_B0_ms=fa['request_ms'],request_B1_ms=ob['request_ms'],
                 request_reduction_pct=pct(fa['request_ms'],ob['request_ms']),joint_B0_ms=fa['joint_finish_ms'],joint_B1_ms=ob['joint_finish_ms'],
                 joint_reduction_pct=pct(fa['joint_finish_ms'],ob['joint_finish_ms']),top1_agree=int((a[5].argmax(axis=2)==b[5].argmax(axis=2)).sum()),
                 positions=int(np.prod(diff.shape[:2])),max_logit_delta=float(np.max(diff)),mean_logit_delta=float(np.mean(diff)),gpu_reference_decode_ms=gpu,
                 gpu_reference_request_ms=gpu+raw['prefix_ticks']/MS)
        print(c,peers,gb,*(round(row[k],6) for k in ('decode_reduction_pct','request_reduction_pct','joint_reduction_pct','max_logit_delta')),row['top1_agree'])
        groups.append(row)
        for k in sorted(set(a[8])|set(b[8])):
            categories.append(dict(**base,category=k,B0_us=a[8][k]/1200000,B1_us=b[8][k]/1200000,saved_us=(a[8][k]-b[8][k])/1200000))
        cum=0
        for i in range(32):
            cum+=a[4][i]-b[4][i]
            rr=b[6][i*12:i*12+12]
            per_step.append(dict(**base,step=i+1,B0_us=a[4][i]/1200000,B1_us=b[4][i]/1200000,cumulative_saving_us=cum/1200000,
                GPU_layers=sum(v['resource']=='gpu' for v in rr),mean_eta_before=statistics.mean(float(v['eta_before']) for v in rr),
                min_eta_before=min(float(v['eta_before']) for v in rr),max_eta_before=max(float(v['eta_before']) for v in rr)))
        if (peers,gb)==(16,8):
            hold=R/f'hold{c}/b2-c{c}-k1024'
            assert read(hold/'summary.json')['input_sha256']!=read(R/f'p2-{c}-1024-62024/b2-c{c}-k1024/summary.json')['input_sha256']
            for v in [prior(c)]+[cal(c,hold,n) for n in (2,4,8)]:
                counterfactual(c,v,b[6])
                if v['samples']==2:assert v['matching_prefix_calls']==384
                sensitivity.append(v)
    assert len(groups)==6 and len(arms)==12 and len(per_step)==192 and len(layers)==72
    for n,data in [('paired',groups),('arms',arms),('switches',layers),('steps',per_step),('calibration',sensitivity),('components',categories)]:write(n,data)
    summary=dict(pairs=len(groups),steps=192,per_arm_AS_calls=384,feedback_decisions=len(groups)*384,all_AS_calls=384*len(arms),
        PIM_checks=sum(v['pim_checks'] for v in arms),GPU_calls=sum(v['GPU_calls'] for v in arms),matched_positions=sum(v['top1_agree'] for v in groups),
        total_positions=sum(v['positions'] for v in groups),pilot_shapes=len(screen),exact_shapes=sum(bool(v['initial_device']) for v in screen),
        protocols=sha(Q/'checks/protocol.txt'),method='original algorithm1_subtract; reference history fixed; no free generation claim')
    assert summary['all_AS_calls']==summary['PIM_checks']+summary['GPU_calls']
    print(summary)
    (D/'validated.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':audit()
