"""Human-facing tables from the validated evidence, with full matched denominators."""
from shared import *
def main():
    profiles=table(D/'horizontal-paired-profiles.csv')
    cells=[]
    for shape,rows in groups(profiles,'model','B','C','K').items():
        m,b,c,k=shape
        for op in ('AS','AV'):
            def us(front,seed):
                q=[z for z in rows if z['frontend']==front and z['seed']==seed]
                assert len(q)==1
                return float(q[0][op+'_us'])
            left,right=[us(front,'88731') for front in ('dla','atu_forward')]
            cells.append(dict(model=m,B=b,C=c,K=k,operator=op,DLA_us=left,ATU_us=right,paired_reduction_pct=pct(left,right),
               DLA_prior_us=us('dla','62024'),ATU_prior_us=us('atu_forward','62024')))
    write('horizontal-native-operators.csv',cells)
    grid=table(D/'horizontal-replay.csv')
    counts=[]
    for arm in ('PAISE','AttAcc-placement','AB-fixed-K'):
        data=[x for x in grid if x['system']==arm]
        rows=[q for q in data if q['fits']=='1']
        assert all(float(q['request_speedup'])>0 for q in rows)
        counts.append(dict(arm=arm,shapes_R=len(data),eligible=len(rows),ineligible=len(data)-len(rows),
            gpu_route=sum(q['AS_layers']==q['AV_layers']=='0' for q in rows),
            faster_decode=sum(float(q['decode_speedup'])>1+1e-10 for q in rows),
            faster_request=sum(float(q['request_speedup'])>1+1e-10 for q in rows),
            tied_request=sum(abs(float(q['request_speedup'])-1)<=1e-10 for q in rows),
            slower_request=sum(float(q['request_speedup'])<1-1e-10 for q in rows),
            still_faster_plus10=sum(float(q['request_at_plus10pct'])>1+1e-10 for q in rows),
            changing_sign_pm10=sum((float(q['request_at_minus10pct'])-1)*(float(q['request_at_plus10pct'])-1)<0 for q in rows)))
    write('horizontal-counts.csv',counts)
    paired=[]
    for shape,vs in groups(grid,'model','B','C','K','R').items():
        by={x['system']:x for x in vs}
        a=by['AB-fixed-K'];b=by['PAISE']
        if a['fits']!=b['fits'] or a['fits']=='0':continue
        paired.append(dict(model=shape[0],B=shape[1],C=shape[2],K=shape[3],R=shape[4],
            AB_vs_PAISE_decode_saving_pct=pct(float(b['decode_ms']),float(a['decode_ms'])),
            AB_vs_PAISE_request_saving_pct=pct(float(b['request_ms']),float(a['request_ms'])),
            AB_vs_GPU_request_saving_pct=pct(float(by['GPU']['request_ms']),float(a['request_ms'])),
            AB_AS_layers=a['AS_layers'],AB_AV_layers=a['AV_layers'],PAISE_AS_layers=b['AS_layers'],PAISE_AV_layers=b['AV_layers']))
    write('horizontal-paired-requests.csv',paired)
    groups_by_op=[]
    for (m,op),items in groups(cells,'model','operator').items():
        x=[q['paired_reduction_pct'] for q in items]
        groups_by_op.append(dict(model=m,op=op,shapes=len(x),median_reduction_pct=statistics.median(x),minimum_pct=min(x),maximum_pct=max(x),ATU_faster=sum(y>0 for y in x)))
    write('horizontal-native-operator-summary.csv',groups_by_op)
    print(counts)
    receipt('summary')
if __name__=='__main__':main()
