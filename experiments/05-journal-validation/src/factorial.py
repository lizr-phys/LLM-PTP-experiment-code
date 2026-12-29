"""Twelve conditional effects and timing decomposition on the eight matched arms."""
from mechanisms import *
import itertools
base=R/'results'
arms={'000':base/'all-off-20261119','100':base/'atu-only',
      **{tag:base/'common-gpu-only-20261124.ZNvBr5'/tag for tag in ('010','001')},
      **{tag:O/('joint-prefix-'+name+'-s768-o16') for tag,name in [('110','no-c'),('101','no-b'),('011','no-a'),('111','full')]}}
def category(name):
    if name=='kv.k.index':return 'K_index'
    if name.startswith('kv.k.'):return 'K_transfer_sync'
    if name=='as.input':return 'AS_separate_input'
    if name in ('as.kernel','as.align'):return 'AS_kernel_align'
    if name.startswith('as.'):return 'AS_return_reduce'
    if name.endswith(('.placement','.feedback')):return 'feedback'
    return 'other'
def factorial():
    total={};z={};out=[];stages=[]
    for tag,p in sorted(arms.items()):
        a=complete(p); t=a['timing']; m=read(p/'manifest.json')
        b=Counter()
        for x in table(p/'operators.csv'):
            if x['phase']=='decode':b[category(x['name'])]+=int(x['duration_ticks'])
        assert sum(b.values())==t['simulated_ticks']==sum(int(x['duration_ticks']) for x in table(p/'tokens.csv'))
        assert a['feedback']['gpu_switch_calls']==0 and a['feedback']['updates']==108*int(tag[1])
        assert t['start_tick']==67369069000
        setup=sum(q['duration_ticks'] for q in t['components'] if q['phase']=='initialization' and q['category'] in ('atu_setup','remap_setup'))
        assert setup==18432000
        total[tag]=sum(b.values());z[tag]=b
        stages.append(dict(arm='ABC'+tag,frontend=m['frontend'],mapping=m['key_layout'],policy=m['feedback']['rule'],
            decode_ms=sum(b.values())/MS,request_ms=t['end_tick']/MS,common_table_charge_us=setup/US,
            **{k+'_us':b[k]/US for k in ('K_index','K_transfer_sync','AS_separate_input','AS_kernel_align','AS_return_reduce','feedback','other')}))
    for i,name in enumerate('ABC'):
        for tag in sorted(z):
            if tag[i]!='0':continue
            ab=tag[:i]+'1'+tag[i+1:]
            saved=total[tag]-total[ab]
            row=dict(factor=name,off='ABC'+tag,on='ABC'+ab,decode_saving_us=saved/US,decode_saving_pct=100*saved/total[tag],
                     request_saving_pct=100*saved/(total[tag]+67369069000),
                     **{k+'_saving_us':(z[tag][k]-z[ab][k])/US for k in ('K_index','K_transfer_sync','AS_separate_input','AS_kernel_align','AS_return_reduce','feedback','other')})
            out.append(row)
    write('ABC-8-arms.csv',stages);write('ABC-12-effects.csv',out)
    contrasts=[]
    for i,j in itertools.combinations(range(3),2):
        k=3-i-j
        for fixed in ('0','1'):
            def effect(v):
                tag=['0']*3;tag[k]=fixed;tag[j]=v
                before=total[''.join(tag)];tag[i]='1'
                return (before-total[''.join(tag)])/US
            contrasts.append(dict(first='ABC'[i],second='ABC'[j],held='ABC'[k],condition=fixed,
                first_saving_second_off_us=effect('0'),first_saving_second_on_us=effect('1'),interaction_us=effect('1')-effect('0')))
    write('ABC-interactions.csv',contrasts)
    print('conditional effects',[(x['off'],x['on'],round(x['decode_saving_us'],4)) for x in out])
def boundaries():
    path=O/'fig8-counterparts';detail=table(path/'phase-detail.csv')
    totals=[]
    for (c,),items in groups(detail,'context').items():
        by=groups(items,'case')
        for op in ('as','av'):
            hashes=[v['output_sha256'] for v in items if v['case'].endswith('-active') and v['operator']==op]
            assert len(hashes)==3 and len(set(hashes))==1
        for col,label in [('ingress_ready_ticks','last_ingress_ready'),('path_ticks','query_to_result_link'),('path_ticks','query_with_same_resource_fusion'),
                          ('same_gpu_resource_path_including_kv_ticks','with_same_resource_kv')]:
            def us(key):
                rows=by[(key+'-active',)]
                assert len(rows)==2
                return sum(int(x[col])-(int(x['reduce_ticks']) if label=='query_to_result_link' else 0) for x in rows)/US
            direct,dla,atu=map(us,('direct','dla','forward'))
            ref=next(x for x in read(path/'boundary-sensitivity.json') if str(x['context'])==c and x['scope']==label)
            assert math.isclose(atu/direct,ref['atu_norm']) and math.isclose(dla/direct,ref['dla_norm'])
            totals.append(dict(C=c,phase='causal_prefill_slice' if int(c)<512 else 'first_decode',scope=label,direct_us=direct,
              DLA_us=dla,ATU_us=atu,ATU_over_direct=atu/direct,DLA_over_direct=dla/direct,ATU_saving_vs_DLA_pct=pct(dla,atu)))
    write('A-timing-boundaries.csv',totals)
def migration_cost():
    audit=read(D/'C-validation.json');budget=audit['request_budget_us']
    m=read(FULL/'manifest.json')['workload']
    hw=Hardware(src(T/m['hardware']))
    # Four simulated reductions of 12 x 3 64-bit counters, 33 adds and 5 compare/control operations.
    scan=4*hw.cost(288,8,38,1,descriptor=True).upper_ticks/US
    rows=[]
    for fee in (0,scan,1,5,10):
        for hidden in (0,.25,.5,.75,1):
            copy=audit['overlapping_copy_us']
            for setup in (0,7.68):
                rows.append(dict(assumed_hidden_fraction=hidden,extra_controller_us=fee,charge_shadow_only_when_enabled_us=setup,
                    residual_gain_us=budget-fee-setup-(1-hidden)*copy,
                    minimum_hidden_fraction=max(0,1-(budget-fee-setup)/copy)))
    write('C-overlap-sensitivity.csv',rows)
    print('4 reductions, analytical us',scan)
if __name__=='__main__':
    factorial();boundaries();migration_cost();receipt('factorial')
