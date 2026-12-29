"""Estimate the decision threshold using prior samples ONLY."""
from reference import *
from dataclasses import replace
LIMIT=975
def prior(b,c,k=LIMIT):
    p=Q/'results'/f'd{b}-{c}-{k}-62024'/f'b{b}-c{c}-k{k}'
    status=json.loads((p/'summary.json').read_text())
    assert status['seed']==62024 and status['numerical_checks']==4 and status['frontend']=='dla'
    z=list(csv.DictReader((p/'native.csv').open()))
    params={}
    for op,short in zip(ATTENTION,('AS','AV')):
        rr=[r for r in z if r['operator']==short]
        assert len(rr)==2
        def median(k):return round(st.median(int(r[k]) for r in rr))
        native=median('pim_compute')+median('transfer')+median('sync')
        params[op]=dict(gpu_ticks=median('gpu_ticks'),pim_ticks=native,
                 runtime_ticks=median('pim_ticks')+median('kv_mirror_ticks')-native,
                 load_ticks=status['initialization'][short]['transfer'], common_kv_ticks=median('kv_mirror_ticks'))
    return params
def exact(b,c,cap=LIMIT):
    pack=Q/'results'/f'pack-{b}-{c}-{cap}.json'
    if not pack.exists():return {}
    k=json.loads(pack.read_text());hw=Hardware(HW)
    # Same source size, geometry and SIMT timing as the native initialization.
    hw.pack_cost=lambda layout,source:hw.trace_cost(k['detail'])
    alg=StaticScheduler(replace(spec,max_sequence=cap),hw,c,b)
    v=prior(b,c,cap)[ATTENTION[0]]
    plan=alg.decide(ATTENTION[0],Layout(12*b,cap,64,64,4),v['gpu_ticks'],v['pim_ticks'],v['load_ticks'],(c-1)*2*b*768,v['runtime_ticks'])
    P=v['pim_ticks']+v['runtime_ticks']
    assert abs(plan.incentive_ticks-12*((cap-c)*(v['gpu_ticks']-P)-v['load_ticks']-k['ticks']))<1e-3
    return dict(pack_ticks=k['ticks'],static_ticks=plan.incentive_ticks,initial_device=plan.resource,eta=(1+plan.incentive_ticks/P if plan.resource=='pim' else ''))
def grid():
    data=[]
    for f in sorted((Q/'results').glob('d*-62024/*/summary.json')):
        z=json.loads(f.read_text())
        b=z['batch'];c=z['context'];cap=z['capacity'];v=prior(b,c,cap)[ATTENTION[0]]
        P=v['pim_ticks']+v['runtime_ticks']
        data.append(dict(batch=b,context=c,limit=cap,seed=62024,AS_gpu=v['gpu_ticks'],AS_predicted=P,transfer=v['load_ticks'],
             screening_pack_only=z['initialization']['AS']['dla'],**exact(b,c,cap)))
    with (Q/'analysis'/'screen.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,dict.fromkeys(k for r in data for k in r))
        writer.writeheader();writer.writerows(data)
    print('count',len(data))
    for r in data:
        if 'eta' in r:print(r['batch'],r['context'],r['limit'],r['static_ticks'],r['initial_device'],r['eta'])
if __name__=='__main__':grid()
