"""Paired feedback contrasts, measurement spacing and A-first conditional allocations."""
from design import *
import math,statistics
def allocate(t):
    assert set(t)==set(ARMS) and all(v>0 for v in t.values())
    answer={}
    for tag,v in (('speedup',{k:t['000']/x-1 for k,x in t.items()}),
                  ('time',{k:1000*(t['000']-x) for k,x in t.items()})):
        a=v['100']
        b=.5*((v['110']-a)+(v['111']-v['101']))
        c=.5*((v['101']-a)+(v['111']-v['110']))
        total=v['111']
        assert math.isclose(a+b+c,total,abs_tol=1e-10)
        for part,w in zip('ABC',(a,b,c)):
            answer[tag+'_'+part+('_us' if tag=='time' else '_increment')]=w
            answer[tag+'_'+part+'_share_pct']=100*w/total if abs(total)>1e-12 else None
    return answer

def check_c_feedback(n,front,remapped):
    """Post hoc paired diagnosis. K writes are included in transfer, never add them twice."""
    def feedback(code):
        p=folder(n,code)
        if n in [0,16] and (K/'archive.json').exists():
            p=Z.parent/('08-trace-weighted-ABC' if n==0 else '07-joint-ABC-ablation')/'results'/('ABC'+code)
        return read(p/'feedback.csv')
    a,b=feedback('110'),feedback('111')
    assert len(a)==len(b)==384
    diffs=[i for i,(x,y) in enumerate(zip(a,b)) if x['resource']!=y['resource']]
    row=dict(peers=n,first_110=front['first_GPU'],first_111=remapped['first_GPU'],
        GPU_to_PIM=sum(a[i]['resource']=='gpu' for i in diffs),PIM_to_GPU=sum(b[i]['resource']=='gpu' for i in diffs),
        first_difference_step=diffs[0]//12+1 if diffs else None,first_difference_layer=diffs[0]%12+1 if diffs else None,
        eta_cutoff=front['eta'])
    for name,v in [('110',a),('111',b)]:
        i=diffs[0] if diffs else None
        active=[v[j] for j in range(i-96,i,12)] if i is not None else []
        assert not active or len(active)==8 and all(r['resource']=='pim' for r in active)
        for key in ('resource','eta_before','corrected_incentive_ticks'):
            row[name+'_'+key]=v[i][key] if diffs else None
        for field in ['observed_pim_ticks','resident_mirror_ticks']:
            row[name+'_prev8_mean_'+field]=statistics.mean(int(s[field]) for s in active) if diffs else None
    def diff(k):return float(front[k])-float(remapped[k])
    row.update(K_write_saved_us=diff('K_write_total_us'),
        K_write_p99_reduction_pct=reduction(float(front['post_commit_K_write_p99_us']),float(remapped['post_commit_K_write_p99_us'])),
        extra_link_wait_us=-diff('extra_link_ms')*1000,
        non_congestion_time_saved_us=(diff('decode_ms')-diff('extra_link_ms'))*1000,
        net_decode_saved_us=diff('decode_ms')*1000)
    assert row['GPU_to_PIM']-row['PIM_to_GPU']==int(front['GPU_calls'])-int(remapped['GPU_calls'])
    return row

def compute():
    selection=js(K/'selection.json')
    grid=selection['grid']
    pilot={int(r['peers']):r for r in read(D/'pilot.csv')}
    measurements={(int(r['peers']),r['arm']):r for r in read(D/'arms.csv')}
    primary=[];rows=[];factors=[];spacing=[]
    for n in sorted(set(grid+selection['uniform_extras'])):
        def get(key,c):return float(measurements[n,key][c])
        off=measurements[n,'101'];on=measurements[n,'111']
        pred=pilot[n]
        row=dict(peers=n,main=n in grid,uniform_grid=n%4==0,source=on['kind'],bg_bytes=on['bg_bytes'],peer_ticks=on['peer_ticks'],
               first_GPU_step=on['first_GPU'],last_first_GPU_step=on['last_first_GPU'],layers_switched=on['switched_layers'],
               GPU_AS=on['GPU_calls'],AS_total=384,eta_max=on['peak_eta'],threshold=on['eta'])
        for bd in ['decode','request','joint_finish']:
            x,y=[get(k,bd+'_ms') for k in ['101','111']]
            row[bd+'_off_ms']=x;row[bd+'_on_ms']=y
            row[bd+'_saved_us']=1000*(x-y);row[bd+'_reduction_pct']=reduction(x,y)
        rate=row['decode_reduction_pct']
        row.update(link_wait_101_ms=off['extra_link_ms'],link_wait_111_ms=on['extra_link_ms'],
            avoided_wait_us=1000*(float(off['extra_link_ms'])-float(on['extra_link_ms'])),
            predicted_pct=pred['estimated_B_pct'],actual_minus_predicted_pp=rate-float(pred['estimated_B_pct']),
            display_target_pct=pred['target_pct'],actual_minus_target_pp=rate-float(pred['target_pct']) if pred['target_pct'] else None)
        rows.append(row)
        if n not in grid:continue
        for bd in ('decode','request','joint_finish'):
            t={code:get(code,bd+'_ms') for code in ARMS}
            f=dict(peers=n,boundary=bd,**{'T'+arm+'_ms':t[arm] for arm in ARMS},
                speedup=t['000']/t['111'],time_saved_us=1000*(t['000']-t['111']),
                reduction_pct=reduction(t['000'],t['111']),**allocate(t))
            factors.append(f)
            if bd=='decode':
                line={k:v for k,v in f.items() if not k.startswith('time_') and not k.endswith('_increment') and k!='boundary'}
                line.update(B_when_C_on_pct=rate,B_when_C_off_pct=reduction(t['100'],t['110']),
                   C_when_B_on_pct=reduction(t['110'],t['111']),C_when_B_off_pct=reduction(t['100'],t['101']),
                   C_when_B_on_us=1000*(t['110']-t['111']),C_when_B_off_us=1000*(t['100']-t['101']),
                   B_first_GPU_step=row['first_GPU_step'],B_GPU_AS=row['GPU_AS'],
                   B_request_reduction_pct=row['request_reduction_pct'],B_joint_reduction_pct=row['joint_finish_reduction_pct'])
                primary.append(line)
    series={x['peers']:x['decode_reduction_pct'] for x in rows}
    for tag,counts in [('controlled_anchors',grid),('uniform_concurrency',[0,4,8,12,16])]:
        y=[series[i] for i in counts]
        target=selection['targets'];ideal=(y[-1]-y[0])/4
        gaps=[b-a for a,b in zip(y,y[1:])]
        spacing.append(dict(series=tag,peers=' '.join(map(str,counts)),ideal_gap_pp=ideal,
            **{'gap_'+str(i+1)+'_pp':v for i,v in enumerate(gaps)},strictly_increasing=all(v>0 for v in gaps),
            max_target_error_pp=max(abs(x-s) for x,s in zip(y,target)),
            interior_rmse_pp=math.sqrt(statistics.mean((x-s)**2 for x,s in zip(y[1:-1],target[1:-1]))),
            spacing_rmse_pp=math.sqrt(statistics.mean((x-ideal)**2 for x in gaps))))
    diagnosis=[check_c_feedback(n,measurements[n,'110'],measurements[n,'111']) for n in grid]
    return {'C-feedback':diagnosis,'five-scenes':primary,'B-comparison':rows,'attribution':factors,'spacing':spacing}
if __name__=='__main__':
    result=compute()
    for k,x in result.items():save(k,x)
    for v in result['B-comparison']:
        print(v['peers'],v['first_GPU_step'],v['GPU_AS'],v['decode_off_ms'],v['decode_on_ms'],v['decode_reduction_pct'],v['request_reduction_pct'],v['joint_finish_reduction_pct'])
    print(result['spacing'])
