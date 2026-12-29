"""Select validation cases with an event-cost screen. Never use the fitted numbers as measurements."""
from design import *
from paise.feedback_link_study import SharedReturnLane
from paise.feedback_rule_study import feedback_score
from paise.r2c2_feedback import EMAFeedback
from collections import defaultdict
def compile_rows(path,on):
    groups=defaultdict(dict);offsets=[];ops=read(path/'operators.csv')
    base=js(path/'end.json')['timing'];end=base['simulated_ticks']
    for e in ops:
        if e['phase']!='decode':continue
        j=int(e['token'])*12+int(e['layer']);k=e['name']
        if k.startswith('as.') or k=='attention_scores.feedback':
            groups[j][k]=int(e['duration_ticks'])
        if k=='as.link_return':
            assert len(offsets)==j
            offsets.append((int(e['start_tick'])-base['start_tick'],int(e['read_bytes'])))
    assert len(offsets)==384
    hist=read(path/'feedback.csv') if on else []
    assert len(hist)==384*on
    packets=[]
    for j,(start,size) in enumerate(offsets):
        cost=groups[j]
        assert cost['as.link_return']==service(size)
        if on:
            x=hist[j];assert int(x['layer'])==j%12 and x['resource']=='pim'
            assert int(x['observed_pim_ticks'])==sum(cost.values())-cost['attention_scores.feedback']+int(x['resident_mirror_ticks'])
        packets.append((start,size,sum(cost.values())))
    return end,packets,hist
def predict(case,n,gpu):
    idle,packets,hist=case
    states=[EMAFeedback(.8,8) for _ in range(12)]
    lane=SharedReturnLane(1200000000000,1000,512,n,shard(n)[0] if n else 1,2*MS)
    dt=0;first=None;changed=0
    for j,(offset,size,pim) in enumerate(packets):
        state=states[j%12]
        if hist:
            row=hist[j];p=int(row['predicted_pim_ticks']);u=float(row['static_incentive_ticks'])
            if feedback_score('algorithm1_subtract',u,p,7807898,state.eta)<=0:
                if first is None:first=j//12+1
                dt+=gpu[j]-pim; changed+=1
                continue
        arrival=offset+dt
        if arrival<2*MS:
            lane.start=lane.cursor=max(lane.start,arrival+service(size))
            extra=0
        else:extra=lane.serve(arrival,service(size),size)['extra_ticks']
        dt+=extra
        if hist:state.observe(int(row['observed_pim_ticks'])+extra,p)
    lane.summary(idle+dt)
    return (idle+dt)/MS,first,changed
def main():
    refs={};rough=[]
    path=Q/'results/gpu-4-896-88731/operators.csv'
    gpu={int(e['token'])*12+int(e['layer']):int(e['duration_ticks']) for e in read(path) if e['name']=='attention_scores' and e['phase']=='decode'}
    assert len(gpu)==384
    inputs=[path]
    for n in (0,16):
        p=(E if n==0 else Q)/'analysis/arms.csv'
        inputs.append(p)
        refs[n]={r['label'][-3:]:float(r['decode_ms']) for r in read(p)}
    for n in [0,16]:
        for arm in ARMS:
            p=folder(n,arm)
            for f in ['manifest.json','operators.csv','end.json','placement.json','remap.json','transfers.csv','tokens.csv']+(['feedback.csv'] if arm[1]=='1' else []):
                inputs.append(p/f)
            assert abs(js(p/'end.json')['timing']['simulated_ticks']/MS-refs[n][arm])<1e-12
            for k,v in js(p/'manifest.json')['dependencies'].items():assert sha(T/k)==v,k
    tabs=[compile_rows(folder(0,a),j) for j,a in enumerate(('101','111'))]
    for n in range(17):
        off,_,_=predict(tabs[0],n,gpu);on,first,changed=predict(tabs[1],n,gpu)
        sizes=shard(n)
        rough.append(dict(peers=n,bytes=sum(sizes),max_bytes=max(sizes,default=0),min_bytes=min(sizes,default=0),
          billed_ticks=sum(service(q) for q in sizes),estimated_101_ms=off,estimated_111_ms=on,
          estimated_B_pct=reduction(off,on),estimated_first_GPU=first,estimated_GPU_calls=changed,
          uniform_grid=n%4==0))
    lo,hi=[reduction(refs[n]['101'],refs[n]['111']) for n in [0,16]]
    targets=[lo+(hi-lo)*i/4 for i in range(5)]
    def loss(combination):
        return sum((rough[n]['estimated_B_pct']-t)**2 for n,t in zip(combination,targets[1:-1]))
    pick=min(itertools.combinations(range(1,16),3),key=loss)
    grid=[0,*pick,16];extra=sorted(set([4,8,12])-set(grid))
    for r in rough:
        n=r['peers'];r.update(selected=n in grid,target_pct=targets[grid.index(n)] if n in grid else None)
        print(n,round(r['estimated_B_pct'],5),r['estimated_first_GPU'],r['estimated_GPU_calls'],'*' if r['selected'] else '')
    jobs=[(n,a) for n in pick for a in ARMS]+[(n,a) for n in extra for a in ['101','111']]
    save('pilot',rough)
    inputs+=[K/'design.txt',Z/'src/design.py',Z/'src/pilot.py',D/'pilot.csv']
    dump(K/'selection.json',dict(primary='B reduction on decode, 101 to 111',grid=grid,uniform_extras=extra,
         endpoints=[lo,hi],targets=targets,candidate_triples=455,predicted_squared_error=loss(pick),jobs=jobs,
         hashes={str(p.relative_to(T)):sha(p) for p in inputs}))
    print('Locked',grid,'plus',extra,'additional native cells',len(jobs))
if __name__=='__main__':main()
