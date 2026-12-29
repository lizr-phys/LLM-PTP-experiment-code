"""Independent event-level checks of all eight factorial cells and calibration sensitivity."""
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
def cal(c,p,n,cap=975):
    a=read(p/'summary.json')
    rr=[v for v in rows(p/'native.csv') if v['operator']=='AS'][:n]
    assert len(rr)==n and a['batch']==4 and a['context']==c and a['capacity']==cap and a['numerical_checks']==2*a['samples']
    def val(field):return round(statistics.median(int(v[field]) for v in rr))
    P=val('pim_ticks')+val('kv_mirror_ticks');G=val('gpu_ticks')
    setup=a['initialization']['AS']['transfer']+read(R/f'pack-4-{c}-{cap}.json')['ticks']
    u=12*((cap-c)*(G-P)-setup)
    return dict(c=c,cap=cap,frontend=a['frontend'],seed=a['seed'],samples=n,gpu=G,predicted=P,setup=setup,score=u,starts='PIM' if u>0 else 'GPU',
                threshold=1+u/P if u>0 else '',pct_to_zero=100*u/(12*(cap-c)*P))
def prior(c):return cal(c,R/f'd4-{c}-975-62024/b4-c{c}-k975',2)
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
def run(label):
    a_on,b_on,c_on=map(int,label[-3:])
    c,peers,gb,cap=896,16,8,975
    arm='B1' if b_on else 'B0'
    p=R/label
    assert int((Q/'logs'/(label+'.exit')).read_text())==0
    m=read(p/'manifest.json');r=read(p/'end.json');place=read(p/'placement.json')
    for k,v in m['dependencies'].items():assert sha(T/k)==v,k
    assert (m['b'],m['steps'],m['c'],m['seed'],m['calibration_seed'],m['smoothing'],m['window'],m['arrival_ms'],m['tick_hz'])==(4,32,c,88731,62024,.8,8,2,MS*1000)
    assert m['peers']==peers and m['bg_gib']==(gb if peers else 0) and m['method']==('static' if arm=='B0' else 'algorithm1_subtract')
    assert (m['A'],m['B'],m['C'])==(a_on,b_on,c_on)
    assert m['model_max']==1024 and m['limit']==cap and m['prior']=='shared DLA'
    assert m['frontend']==('atu_forward' if a_on else 'dla')
    z=prior(c)
    assert z['score']>0 and z['score']==place['coefficients'][0]['incentive_ticks']
    near(z['threshold'],r['eta_threshold'])
    assert place['horizon']==cap-c and len(place['plan'])==12
    assert all(x=={'attention_scores':'pim','attention_values':'gpu'} for x in place['plan'].values())
    ref=R/f'gpu-4-{c}-88731'
    gpu=read(ref/'end.json')
    assert sha(ref/'prefix.npz')==gpu['prefix_hash'] and gpu['weights']==m['weight_sha']
    with np.load(ref/'prefix.npz',allow_pickle=False) as data:first=data['prompt'][:,-1].tolist()
    assert r['input_tokens']==[first]+gpu['tokens'][:31]
    assert len(r['workload'])==32 and all(i['layer_count']==12 and i['context_length']==c+j for j,i in enumerate(r['workload']))
    t=r['timing'];end=t['end_tick'];start=t['start_tick'];pref=r['prefill_ticks'];dec=t['simulated_ticks']
    assert pref==gpu['prefix_ticks'] and start==pref+r['init_ticks'] and end-start==dec
    logits=np.load(p/'logits.npy',allow_pickle=False)
    assert sha(p/'logits.npy')==r['logits_sha256'] and logits.shape==(32,4,50257)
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
            milestones.append(dict(label=label,context=c,peers=peers,gib=m['bg_gib'],layer=l,updates=updates,first_GPU=assignments.index('gpu')+1 if 'gpu' in assignments else '',GPU_calls=assignments.count('gpu'),last_eta=eta,threshold=z['threshold']))
    assert checks==r['checked_PIM']==len(times)
    assert checks+len(gpu_calls)==384
    bus=r['ledger'];trans=rows(p/'transfers.csv')
    assert start+2*MS<=bus['start_tick']<=start+2*MS+max(t[2] for t in times)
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
    rec=dict(label=label,A=a_on,B=b_on,C=c_on,decode_ticks=dec,prefill_ms=pref/MS,init_ms=r['init_ticks']/MS,decode_ms=dec/MS,request_ms=end/MS,extra_link_ms=budget['link_contention']/MS,
        scheduler_us=1000*budget['scheduler']/MS,remaining_ms=bus['peer_remaining_ticks']/MS,joint_finish_ms=(end+bus['peer_remaining_ticks'])/MS,
        first_GPU=min(gpu_calls,default=''),GPU_calls=len(gpu_calls),pim_checks=checks,eta=z['threshold'],top1_equal_GPU=int((np.array(r['tokens'])==np.array(gpu['tokens'][:32])).sum()))


    proof=read(p/'remap.json')
    assert proof['mode']==('migrate' if c_on else 'fixed')
    assert proof['verified_layers']==12*c_on and len(proof['swaps'])==4
    assert proof['copy_overlap']=='gpu-tail' and proof['copy_policy']=='fill-idle'
    assert proof['hidden_ticks']+proof['exposed_ticks']==proof['background_ticks']
    assert budget['remap_exposed']==proof['exposed_ticks']
    assert (proof['commit_after_step']==3 if c_on else proof['commit_after_step'] is None)
    banks=rows(p/'banks.csv')
    fg={(int(v['step']),int(v['layer'])):v for v in banks if v['phase']=='foreground_k'}
    assert len(fg)==384 and len(banks)==384+24*c_on
    for (j,l),r0 in fg.items():
        assert int(r0['active'])==(j>=4 and c_on)
        assert int(r0['writes'])==192 and int(r0['reads'])==0
        assert int(r0['peak_channel'])==(32 if j>=4 and c_on else 48)
    if c_on:
        assert proof['verified_words_per_layer']==4*31*16
        assert proof['native_bytes_each_direction']==4*3*16*32*12
        bg=rows(p/'background.csv')
        assert sum(int(r0['duration_ticks']) for r0 in bg)==proof['background_ticks']
        windows=proof['background_windows']
        assert len(windows)==1
        win=windows[0]
        assert win['step']==3 and win['hidden_ticks']==min(win['native_ticks'],win['gpu_suffix_ticks'])
        assert win['exposed_ticks']==max(0,win['native_end_tick']-win['gpu_end_tick'])
        assert Counter(v['name'] for v in bg)==Counter({'c.patch':12,'c.copy':12,'c.clear':12,'c.publish':12})
    else:assert not proof['background_windows'] and not proof['background_ticks']
    def us(ticks):return ticks*1000/MS
    post=[costs[j,l]['kv.k.write'] for j,l in fg if j>=4]
    assert len(post)==336
    rec.update(peak_k_writes=int(fg[4,0]['peak_channel']),commit_step=4 if c_on else '',
        post_commit_K_write_mean_us=us(statistics.mean(post)),
        post_commit_K_write_p99_us=us(sorted(post)[math.ceil(len(post)*.99)-1]),
        K_write_total_us=us(sum(v['kv.k.write'] for v in costs.values())),
        software_lookup_us=us(sum(v['c.software_index'] for v in costs.values())),
        background_us=us(proof['background_ticks']),hidden_us=us(proof['hidden_ticks']),
        exposed_us=us(proof['exposed_ticks']),verified_layers=proof['verified_layers'],
        service_start_delay_us=us(bus['start_tick']-start-2*MS))
    timeline=[]
    for j,ticks in sorted(sums.items()):
        timeline.append(dict(label=label,step=j+1,context=c+j,decode_ms=ticks/MS,
            GPU_AS=gpu_calls.count(j+1),PIM_AS=12-gpu_calls.count(j+1),active=int(fg[j,0]['active']),
            K_peak=int(fg[j,0]['peak_channel']),K_write_us=us(sum(costs[j,l]['kv.k.write'] for l in range(12))),
            link_wait_us=us(sum(int(i['duration_ticks']) for i in ops if i['phase']=='decode' and int(i['token'])==j and i['category']=='link_contention'))))
    return m,r,place,rec,timeline,logits,hist,milestones,budget

def calibrations():
    base=R/'d4-896-975-62024/b4-c896-k975'
    alt=R/'p4-896-975-62024/b4-c896-k975'
    hold=R/'hold975/b4-c896-k975'
    assert read(base/'summary.json')['input_sha256']==read(alt/'summary.json')['input_sha256']!=read(hold/'summary.json')['input_sha256']
    data=[cal(896,R/f'd4-896-{k}-62024/b4-c896-k{k}',2,k) for k in [973,974,975,976,1024]]
    assert [r['starts'] for r in data]==['GPU','GPU','PIM','PIM','PIM']
    assert data[2]['score']==7880052
    data.extend(cal(896,hold,n) for n in (2,4,8))
    data.append(cal(896,alt,2))
    write('calibration',data)
    print('calibration',[(v['frontend'],v['seed'],v['samples'],v['cap'],v['score'],v['threshold']) for v in data])
    return data

def audit():
    import itertools
    assert all(int((Q/'logs'/f'{k}.exit').read_text())==0 for k in
        ('d1','d2','a1','pack0','ref4','dla973','atu973','pack973','more1','more2','pack975','atu975','hold','packnear','suite0','suite1'))
    assert all(read(f)['rc']==0 for f in (Q/'logs').glob('*.json'))
    assert len(rows(D/'screen.csv'))==15
    assert (Q/'checks/initial-head.txt').read_text().strip()==subprocess.check_output(['git','rev-parse','HEAD'],cwd=T,text=True).strip()
    assert (Q/'checks/initial-status.txt').read_text()==subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=T,text=True)
    samples=calibrations()
    cells={};records=[];timeline=[];switches=[];budget=[];sensitivity=[]
    for bits in itertools.product('01',repeat=3):
        label='ABC'+''.join(bits)
        m,r,p,summary,steps,logits,hist,events,cost=run(label)
        if cells:
            m0,r0,p0,_=cells['ABC000']
            for k in m0:
                if k not in ('started','label','method','A','B','C','argv','frontend'):assert m[k]==m0[k],k
            assert p0==p and r0['input_tokens']==r['input_tokens'] and r0['prefill_ticks']==r['prefill_ticks']
            assert r0['init_ticks']==r['init_ticks']
        if hist:
            for v in samples:
                if v['cap']!=975:continue
                d=dict(label=label,**v)
                counterfactual(896,d,hist)
                if v['seed']==62024 and v['frontend']=='dla':assert d['matching_prefix_calls']==384
                sensitivity.append(d)
        cells[label]=m,r,p,logits
        records.append(summary);timeline.extend(steps);switches.extend(events)
        budget.extend(dict(label=label,category=k,ticks=t,ms=t/MS) for k,t in sorted(cost.items()))
        print('verified',label,summary['decode_ms'],summary['GPU_calls'],summary['top1_equal_GPU'],flush=True)
    rec={r['label']:r for r in records}
    edges=[]
    def compare(name,lo,hi):
        a,b=rec[lo],rec[hi]
        d=dict(mechanism=name,off=lo,on=hi)
        for field in ('decode','request','joint_finish'):
            key=field+'_ms'
            d[field+'_saved_ms']=a[key]-b[key]
            d[field+'_saved_pct']=pct(a[key],b[key])
        d['K_write_saved_us']=a['K_write_total_us']-b['K_write_total_us']
        d['K_p99_saved_pct']=pct(a['post_commit_K_write_p99_us'],b['post_commit_K_write_p99_us'])
        d['post_commit_peak_saved_pct']=pct(a['peak_k_writes'],b['peak_k_writes'])
        d['GPU_calls_delta']=b['GPU_calls']-a['GPU_calls']
        d['link_wait_saved_ms']=a['extra_link_ms']-b['extra_link_ms']
        x,y=cells[lo][3],cells[hi][3]
        d['same_top1']=int((x.argmax(2)==y.argmax(2)).sum())
        d['max_abs_logits_diff']=float(np.abs(x.astype(float)-y.astype(float)).max())
        d['bit_equal']=bool(x.tobytes()==y.tobytes())
        return d
    for i,name in enumerate('ABC',3):
        for lo in rec:
            if lo[i]=='0':edges.append(compare(name,lo,lo[:i]+'1'+lo[i+1:]))
    assert len(edges)==12
    joint=compare('ABC','ABC000','ABC111')
    write('arms',records);write('contrasts',edges);write('full', [e for e in edges if e['on']=='ABC111']+[joint])
    write('steps',timeline);write('switches',switches);write('budget',budget);write('sensitivity',sensitivity)
    effects=[]
    for key in ('decode','request','joint_finish'):
        for n in (1,2,3):
            for names in itertools.combinations('ABC',n):
                diff=0.
                for label,v in rec.items():
                    sign=math.prod(1 if label[3+'ABC'.index(name)]=='1' else -1 for name in names)
                    diff+=sign*v[key+'_ms']
                effects.append(dict(metric=key,term=''.join(names),mean_on_minus_off_or_finite_difference_ms=diff/(2**(3-n))))
    write('effects',effects)
    status=dict(arms=len(cells),steps=len(timeline),AS_calls=384*8,paired_contrasts=len(edges),
        total_native_checks=sum(v['pim_checks'] for v in records),GPU_AS=sum(v['GPU_calls'] for v in records),
        verified_migrated_layers=sum(v['verified_layers'] for v in records),
        equal_top1_vs_frozen_GPU=sum(v['top1_equal_GPU'] for v in records),total_top1=8*128,
        all_dependencies_current=True,baseline_tracked_status_unchanged=True,
        protocol_sha256=sha(Q/'checks/protocol.txt'),reference_sha256=sha(R/'gpu-4-896-88731/end.json'),
        full_reduction_pct=joint['decode_saved_pct'],scope='one selected pressure case; no replicate variance')
    assert status['AS_calls']==status['total_native_checks']+status['GPU_AS']
    assert status['verified_migrated_layers']==48
    (D/'validated.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status))
if __name__=='__main__':
    if len(sys.argv)==1:audit()
    elif sys.argv[1]=='cal':calibrations()
    else:
        for label in sys.argv[1:]:print(run(label)[3])
