"""Create compact wide tables from the signed, per-mechanism attribution and latency ledgers."""
from share import D,save,read
import math
def tab(name):return read(D/(name+'.csv'))
def totals():
    out=[]
    for source,x,y in [('gpt2-trace','population-cells','population-shares'),('gpt2-crosscheck','hybrid-cells','hybrid-shares'),('scenario','factorial-inputs','contributions')]:
        key='scenario' if source=='scenario' else 'trace'
        values=tab(y);arms=tab(x)
        for tag,bd in dict.fromkeys((r[key],r['boundary']) for r in values):
            f=bd if bd.endswith('_ms') else bd+'_ms'
            rows=[r for r in values if (r[key],r['boundary'])==(tag,bd)]
            cell={v['arm'][-3:]:float(v[f]) for v in arms if v[key]==tag}
            assert len(rows)==6 and len(cell)==8
            speed=cell['000']/cell['111']
            edge=cell['101']-cell['111']
            a=dict(scenario=tag if key=='scenario' else source+'-'+tag,boundary=f[:-3],off_ms=cell['000'],on_ms=cell['111'],
                   speedup=speed,speedup_increment_pct=100*(speed-1),reduction_pct=100*(1-1/speed),
                   saved_us=(cell['000']-cell['111'])*1000)
            for metric,unit in [('speedup_minus_one','speedup'),('latency_ms','time')]:
                for part in 'ABC':
                    v,=[r for r in rows if r['mechanism']==part and r['metric']==metric]
                    a[unit+'_'+part+'_share_pct']=v['share_pct']
                for part in 'ABC':
                    v,=[r for r in rows if r['mechanism']==part and r['metric']==metric]
                    a[part+('_contribution_x' if unit=='speedup' else '_contribution_us')]=float(v['contribution'])*(1 if unit=='speedup' else 1000)
            a.update(B_101_ms=cell['101'],B_111_ms=cell['111'],B_marginal_reduction_pct=100*edge/cell['101'],B_saved_us=edge*1000)
            out.append(a)
    return out
def benefit():
    out=[]
    for r in tab('expectation'):
        if r['case']!='primary':continue
        n=int(r['requests']);initial=int(r['initial_pim_requests'])
        p=dict(model=r['model'],trace=r['trace'],requests=n,resident=initial,resident_pct=100*initial/n,
               contended=r['contended_requests'],contended_pct=100*int(r['contended_requests'])/n,
               peak_peers=r['max_peers'],rerouted=r['switched_requests'],rerouted_pct=100*int(r['switched_requests'])/n,
               changed_calls=r['switched_calls'],decisions=r['decision_calls'])
        for k in ['decode','service','arrival']:
            for suffix in ['mean_off_ms','mean_on_ms','saved_us','mean_reduction_pct','p95_reduction_pct','p99_reduction_pct']:
                p[k+'_'+suffix]=r[k+'_'+suffix]
        out.append(p)
    return out
if __name__=='__main__':
    t=totals();w=benefit()
    save('ABC-summary.csv',t);save('B-summary.csv',w)
    for r in t:
        if r['boundary']=='decode':
            print(r['scenario'],'speedup %.8f, B 101->111 reduction %.7f%%'%(r['speedup'],r['B_marginal_reduction_pct']),
                   *[round(float(r['speedup_'+m+'_share_pct']),6) for m in 'ABC'])
