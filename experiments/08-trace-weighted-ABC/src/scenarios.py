"""Two measured endpoints of the SAME 896 case. Vary prevalence, never assume it is measured."""
from share import *
def threshold(a0,b0,a1,b1,goal):
    u=a0*(1-goal)-b0;v=a1*(1-goal)-b1
    if u>=0:return 0.
    if v<0:return None
    p=-u/(v-u)
    assert 0<=p<=1 and abs((1-p)*u+p*v)<1.e-12
    return p
def main():
    rows=[];levels=[]
    measured={i:{r['label'][3:]:r for r in read(f)} for i,f in [(0,D/'arms.csv'),(1,Q/'analysis/arms.csv')]}
    for m in ('decode_ms','request_ms','joint_finish_ms'):
        get=lambda i,arm:float(measured[i][arm][m])
        for pp in [0,.001,.01,.05,.1,.25,.5,.75,1.]:
            t={k:get(0,k)*(1-pp)+get(1,k)*pp for k in measured[0]}
            x,y=t['101'],t['111']
            v,_=allocate(t)
            row=dict(boundary=m,synthetic_probability=pp,off_ms=x,on_ms=y,B_saved_us=(x-y)*1000,B_reduction_pct=100*(1-y/x),
                overall_reduction_pct=100*(1-y/t['000']),speedup=t['000']/y)
            for j,v0 in enumerate(v):row[('latency_' if j<3 else 'speedup_')+v0['mechanism']+'_share_pct']=v0['share_pct']
            rows.append(row)
        for goal in [0.,.001,.005,.01,.03,.05]:
            p=threshold(get(0,'101'),get(0,'111'),get(1,'101'),get(1,'111'),goal)
            levels.append(dict(boundary=m,goal_pct=goal*100,min_burst_share_pct=None if p is None else 100*p,feasible=p is not None))
    save('burst-sensitivity.csv',rows);save('burst-thresholds.csv',levels)
    alt=read(Z.parent/'b-boundary-20261215/analysis/paired.csv')
    assert len(alt)==6
    save('previous-B.csv',alt)
    print('16 x 512 MiB endpoint pressure prevalences for decode',levels[:6])
if __name__=='__main__':main()
