"""Match the two frontends for the ACTUAL GPT-2 trace mix; gate C by native geometry."""
from sim import *
from share import allocate
from collect import find,packfile,h,layout_for
from paise.c_key_migration import key_slots
import copy
def check_gate(table):
    info=[]
    for tag in SOURCES:
        for b in mix(tag,BUCKETS[G],BS[G],10):
            z=table[b.n,b.bucket]
            if not z.as_layers:continue
            assert (b.n,b.bucket)==(2,896)
            k=layout_for('AS',h.r.SPECS[G],h.hw,b.n,1024)
            try:key_slots(k,b.bucket,32)
            except ValueError as error:
                assert 'No matched idle' in str(error)
                info.append(dict(trace=tag,first_id=b.reqs[0].rid,b=b.n,bucket=b.bucket,steps=b.r,busy_target_admissible=False,reason=str(error)))
            else:raise RuntimeError('Uncalibrated C migration; do not approximate')
    save('resident-batches.csv',info)
    return info
def alternative(table):
    alt=dict(table);z=copy.copy(table[2,896])
    spec=(G,2,896,1024);cal=[]
    for name,seed in [('prior',62024),('hold',88731)]:
        p=R/('dla-'+name)/'b2-c896-k1024';q=find(spec,seed)
        a,b=[js(f/'summary.json') for f in (p,q)]
        assert a['frontend']=='dla' and a['seed']==b['seed']==seed
        assert a['status']=='passed' and a['numerical_checks']==4
        assert a['input_sha256']==b['input_sha256']
        x,y=[h.r.read_profiles(f.parent)[G,2,896][1024] for f in (p,q)]
        assert x['canonical_kv_ticks']==y['canonical_kv_ticks']
        assert x['AS'].gpu==y['AS'].gpu and x['AS'].load==y['AS'].load
        p_cost=x['AS'].pim+x['AS'].mirror
        cal.append(dict(seed=seed,sample=name,sha256=a['input_sha256'],dla_ticks=p_cost,atu_ticks=y['AS'].pim+y['AS'].mirror,
            dla_check=a['numerical_checks'],atu_check=b['numerical_checks']))
        if name=='prior':
            pack=js(packfile(spec,'AS'))['ticks']
            independent_score=12*((1024-896)*(x['AS'].gpu-p_cost)-x['AS'].load-pack)
            assert independent_score<0 and z.score>0
            cal[-1].update(own_dla_score=independent_score,shared_atu_score=z.score)
        else:
            cal[-1].update(own_dla_score='',shared_atu_score=z.score)
            assert z.holdout==y['AS'].pim+y['AS'].mirror
            z.holdout=p_cost;z.mirror=x['AS'].mirror
            z.before_return=x['AS'].pim-sum(z.terms[0][-2:])
            assert z.before_return>0
    save('frontend-control.csv',cal)
    z.paths={(online,False):path(z,len(z.terms),online) for online in (0,1)}
    alt[2,896]=z
    return alt
def main():
    data=tapes()[G]
    eligible=check_gate(data)
    paired=[];reports=[];per_order=[];link=[]
    for atu,tab in enumerate([alternative(data),data]):
        pool=[];batches=[]
        for tag in SOURCES:
            items,budgets,stats,capped=run_case(G,tab,tag,10,1,32,False)
            assert capped==0
            if atu:
                with gzip.open(R/'requests'/f'primary-{G}-{tag}.csv.gz','rt') as f:
                    assert [{k:str(w) for k,w in row.items()} for row in items]==list(csv.DictReader(f))
            else:save_raw(R/'requests'/f'dla-{G}-{tag}.csv.gz',items)
            assert sum(x['initial_AS']>0 for x in budgets)==sum(v['trace']==tag for v in eligible)
            link.extend(dict(trace=tag,A=atu,**q) for q in stats)
            pool.extend(items);batches.extend(budgets)
            for b in (0,1):
                for c in (0,1):
                    paired.append(dict(trace=tag,arm=f'ABC{atu}{b}{c}',requests=len(items),resident=sum(x['on_pim']+x['switched']>0 for x in items),C_admissions=0,
                       **{k+'_ms':mean(y[k+str(b)] for y in items)/MS for k in ('decode','service','arrival')}))
        for b in (0,1):
            for c in (0,1):
                paired.append(dict(trace='pooled',arm=f'ABC{atu}{b}{c}',requests=len(pool),resident=sum(x['on_pim']+x['switched']>0 for x in pool),C_admissions=0,
                    **{k+'_ms':mean(y[k+str(b)] for y in pool)/MS for k in ('decode','service','arrival')}))
    for tag in [*SOURCES,'pooled']:
        for key in ['decode','service','arrival']:
            t={v['arm'][-3:]:v[key+'_ms'] for v in paired if v['trace']==tag}
            vals,paths=allocate(t)
            reports.extend(dict(trace=tag,boundary=key,**v) for v in vals)
            per_order.extend(dict(trace=tag,boundary=key,**v) for v in paths)
            if key=='decode':print(tag, t['000'],t['111'],*[round(x['share_pct'],6) if x['share_pct'] is not None else 'NA' for x in vals])
    save('population-cells.csv',paired);save('population-shares.csv',reports)
    save('population-orderings.csv',per_order);save('population-link.csv',link)
if __name__=='__main__':main()
