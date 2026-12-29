"""Signed Shapley allocation of elapsed-time savings and of speedup above 1x."""
import csv,itertools,math,sys,json,hashlib
from pathlib import Path
from collections import defaultdict
Z=Path(__file__).resolve().parents[1];D=Z/'analysis'
Q=Z.parent/'abc-joint-20261215';J=Z.parent/'journal-opt-20261215'
def read(f):
    with f.open(newline='') as h:return list(csv.DictReader(h))
def save(f,r):
    assert r
    with (D/f).open('w',newline='') as h:
        w=csv.DictWriter(h,list(r[0]),lineterminator='\n')
        w.writeheader();w.writerows(r)
def allocate(t):
    assert set(t)=={format(n,'03b') for n in range(8)} and min(t.values())>0
    out=[];paths=[];base=t['000'];full=t['111']
    for mode in ['latency_ms','speedup_minus_one']:
        v={k:(base-x if mode=='latency_ms' else base/x-1) for k,x in t.items()}
        gain=v['111']
        marg=defaultdict(list)
        for order in itertools.permutations(range(3)):
            s='000'
            for i in order:
                on=s[:i]+'1'+s[i+1:]
                d=v[on]-v[s]
                marg[i].append(d)
                paths.append(dict(metric=mode,order=''.join('ABC'[j] for j in order),mechanism='ABC'[i],off='ABC'+s,on='ABC'+on,change=d))
                s=on
        shares=[]
        for i,x in enumerate('ABC'):
            phi=math.fsum(marg[i])/6
            alt=0.
            for off in sorted(t):
                if off[i]=='1':continue
                s=off.count('1');weight=math.factorial(s)*math.factorial(2-s)/6
                alt+=weight*(v[off[:i]+'1'+off[i+1:]]-v[off])
            assert math.isclose(phi,alt,abs_tol=1e-12)
            shares.append(phi)
            out.append(dict(metric=mode,mechanism=x,base_ms=base,full_ms=full,overall_reduction_pct=100*(1-full/base),
                overall_speedup=base/full,total_gain=gain,contribution=phi,share_pct=100*phi/gain if abs(gain)>1.e-12 else None,
                min_marginal=min(marg[i]),max_marginal=max(marg[i])))
        assert abs(math.fsum(shares)-gain)<1e-11
        if abs(gain)>1.e-12:assert abs(math.fsum(shares)*100/gain-100)<1.e-5
    return out,paths
def compute(phase='all'):
    rows=[];rpts=[];details=[];source={}
    def inputs(name,file,key):
        source[name]={'file':str(file.relative_to(Z.parent)),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
        a=read(file)
        for r in a:
            rows.append(dict(scenario=name,arm=r[key],decode_ms=float(r['decode_ms']),request_ms=float(r['request_ms']),
                        joint_finish_ms=float(r['joint_finish_ms']) if 'joint_finish_ms' in r else float(r['request_ms'])))
    inputs('native-768-idle',J/'analysis/ABC-8-arms.csv','arm')
    inputs('native-896-16x512MiB',Q/'analysis/arms.csv','label')
    if phase=='all':
        inputs('native-896-idle',D/'arms.csv','label')
        for r in read(D/'probe-times.csv'):
            rows.append(dict(scenario=r['scenario'],arm=r['arm'],decode_ms=float(r['decode_ms']),request_ms=float(r['request_ms']),joint_finish_ms=None))
    for name in dict.fromkeys(r['scenario'] for r in rows):
        local=[r for r in rows if r['scenario']==name]
        assert len(local)==8
        for boundary in ('decode_ms','request_ms','joint_finish_ms'):
            if local[0][boundary] is None:continue
            t={r['arm'][-3:]:r[boundary] for r in local}
            vals,s=allocate(t)
            rpts.extend(dict(scenario=name,boundary=boundary,**v) for v in vals)
            details.extend(dict(scenario=name,boundary=boundary,**v) for v in s)
            if boundary=='decode_ms':
                print(name,round(t['000']/t['111'],6),'saved ms',round(t['000']-t['111'],7),'share latency / speedup',*[round(r['share_pct'],5) for r in vals])
    if phase=='all':
        save('factorial-inputs.csv',rows);save('contributions.csv',rpts);save('orderings.csv',details)
        (Z/'checks/previous.json').write_text(json.dumps(source,indent=2)+'\n')
if __name__=='__main__':compute(*sys.argv[1:])
