"""Read-only cross-check on Windows or Ubuntu. Uses native operator events and separate paired formulas."""
import sys,math,hashlib,gzip,io,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import *
import summarize
offline=(K/'archive.json').is_file()
def near(x,y,tol=1e-9):
    assert math.isclose(float(x),float(y),abs_tol=tol,rel_tol=1e-10),(x,y)
def digest(data):return hashlib.sha256(data).hexdigest()
def getbytes(p):
    if p.is_file():return p.read_bytes()
    return gzip.decompress(p.with_suffix(p.suffix+'.gz').read_bytes())
def old(n):
    if not offline:return E if n==0 else Q
    return Z.parent/('08-trace-weighted-ABC' if n==0 else '07-joint-ABC-ablation')
def check_sources():
    if offline:
        arch=js(K/'archive.json')
        for name,r in arch.items():
            p=(Z/name).resolve();assert p.is_relative_to(Z)
            b=p.read_bytes()
            assert len(b)==r['size'] and digest(b)==r['sha256'],name
            assert digest(gzip.decompress(b) if r['compressed_for_transfer'] else b)==r['source_sha256'],name
        print('archive hashes',len(arch))
    plan=js(K/'selection.json')
    for key,value in plan['hashes'].items():
        entry=Path(key)
        assert entry.parts[0]=='results'
        base={'abc-joint-20261215':old(16),'trace-abc-20261215':old(0)}.get(entry.parts[1],Z)
        assert digest(getbytes(base.joinpath(*entry.parts[2:])))==value,key
    est=read(D/'pilot.csv')
    assert [int(r['peers']) for r in est]==list(range(17))
    for n,row in enumerate(est):
        assert sum(shard(n))==int(row['bytes']) and sum(service(t) for t in shard(n))==int(row['billed_ticks'])
        near(100*(1-float(row['estimated_111_ms'])/float(row['estimated_101_ms'])),row['estimated_B_pct'])
    def error(triple):
        return sum((float(est[n]['estimated_B_pct'])-plan['targets'][i])**2 for i,n in enumerate(triple,1))
    choice=min(itertools.combinations(range(1,16),3),key=error)
    assert [0,*choice,16]==plan['grid']
    near(error(choice),plan['predicted_squared_error'])
    return plan

def check_cells():
    raw=js(K/'raw-hashes.json')
    records=read(D/'arms.csv');keys=set();common=None;traces={}
    tracked=js(D/'validated.json')
    assert len(records)==len(raw)==tracked['cells']
    for r in records:
        label=r['label'];arm=r['arm'];n=int(r['peers']);assert label==name(n,arm) and label not in keys
        keys.add(label)
        p=(old(n)/'results'/('ABC'+arm)) if n in (0,16) else R/label
        stats=js(p/'end.json');manifest=js(p/'manifest.json')
        for fn,s in raw[label].items():
            if fn=='logits.npy':
                assert s==stats['logits_sha256']
                if offline:continue
            assert digest(getbytes(p/fn))==s,(p,fn)
        assert manifest['peers']==n
        if n not in (0,16):
            assert manifest['bytes_per_stream']==shard(n)
            assert int((Z/'logs'/(label+'.exit')).read_text())==0
        prm=[manifest[k] for k in ['limit','model_max','b','c','steps','weight_sha','seed','calibration_seed','window','prior','smoothing','profile']]
        prm.extend([stats['input_tokens'],stats['prefill_ticks'],stats['init_ticks'],js(p/'placement.json')])
        if common is None:common=prm
        else:assert common==prm
        t=stats['timing'];cover=0;dec=0;count=0;gpu=0;busy=0;packets=0;first=None
        for z in csv.DictReader(io.StringIO(getbytes(p/'operators.csv').decode())):
            assert int(z['start_tick'])==cover
            ticks=int(z['duration_ticks'])
            assert ticks>=0
            cover+=ticks;assert int(z['end_tick'])==cover
            if z['phase']!='decode':continue
            dec+=ticks
            if z['name']=='as.kernel':count+=1
            if z['name']=='attention_scores':
                gpu+=1
                if first is None:first=int(z['token'])+1
            if z['category']=='link_contention':busy+=ticks
            if z['name']=='as.link_return':
                packets+=1;assert service(int(z['read_bytes']))==ticks
        assert cover==t['end_tick']==dec+stats['prefill_ticks']+stats['init_ticks']
        assert count==packets==stats['checked_PIM']==int(r['pim_checks']) and count+gpu==384
        assert gpu==int(r['GPU_calls']) and (str(first) if first else '')==r['first_GPU']
        assert int(r['decode_ticks'])==dec==t['simulated_ticks']
        link=stats['ledger']
        assert link['foreground_contention_ticks']==busy and busy==link['peer_service_during_foreground_ticks']
        offered=sum(service(size) for size in shard(n));tail=link['peer_remaining_ticks']
        assert offered==link['peer_initial_ticks']==busy+tail+link['peer_service_outside_foreground_ticks']
        assert int(r['bg_bytes'])==sum(shard(n))
        near(r['decode_ms'],dec/MS);near(r['request_ms'],cover/MS);near(r['joint_finish_ms'],(cover+tail)/MS)
        traces[n,arm]=(dec,cover,cover+tail)
    assert sum(int(r['pim_checks']) for r in records)==tracked['native_pim']
    assert sum(int(r['GPU_calls']) for r in records)==tracked['gpu_as']
    return traces

def check_results(plan,traces):
    results=summarize.compute()
    for table,raw in results.items():
        data=read(D/(table+'.csv'));assert len(data)==len(raw)
        for r,s in zip(data,raw):
            for key,v in s.items():
                if isinstance(v,float):near(v,r[key])
                else:assert (str(v) if v is not None else '')==r[key]
    expected={(n,a) for n in plan['grid'] for a in ARMS}|{(n,a) for n in plan['uniform_extras'] for a in ['101','111']}
    assert set(traces)==expected
    for x in results['B-comparison']:
        n=x['peers']
        for i,b in enumerate(('decode','request','joint_finish')):
            a,c=traces[n,'101'][i],traces[n,'111'][i]
            near(x[b+'_reduction_pct'],100*(a-c)/a)
            near(x[b+'_saved_us'],(a-c)*1000/MS)
    for x in results['attribution']:
        n=x['peers']
        idx=('decode','request','joint_finish').index(x['boundary'])
        t={k:traces[n,k][idx] for k in ARMS}
        for tag,fun in [('speedup',lambda k:t['000']/t[k]-1),('time',lambda k:(t['000']-t[k])*1000/MS)]:
            contrib=dict.fromkeys('ABC',0.)
            for order in ('ABC','ACB'):
                curr='000'
                for a in order:
                    new=''.join('1' if letter==a else b for b,letter in zip(curr,'ABC'))
                    contrib[a]+=(fun(new)-fun(curr))*.5
                    curr=new
            near(sum(contrib.values()),fun('111'))
            if abs(fun('111'))>1e-12:
                for a,v in contrib.items():near(x[f'{tag}_{a}_share_pct'],v*100/fun('111'),1e-6)
                near(sum(x[f'{tag}_{a}_share_pct'] for a in 'ABC'),100,1e-6)
    for line in read(D/'contrasts.csv'):
        p=int(line['peers'])
        near(line['decode_saved_us'],(traces[p,line['off']][0]-traces[p,line['on']][0])*1000/MS)
    return results

def verify():
    assert __debug__
    plan=check_sources()
    for tag in ['pilot','suite0','suite1','launch','verify','summarize']:
        assert (Z/'logs'/(tag+'.exit')).read_text().strip()=='0',tag
    assert all(p.read_text().strip()=='0' for p in (Z/'logs').glob('*.exit'))
    times=check_cells()
    result=check_results(plan,times)
    rec=dict(status='passed',grid=plan['grid'],uniform=plan['uniform_extras'],native_cells=len(times),
             B_pct=[round(v['B_when_C_on_pct'],8) for v in result['five-scenes']],
             B_order=bool(result['spacing'][0]['strictly_increasing']))
    if offline or '--check' in sys.argv:assert js(D/'checked.json')==rec
    else:dump(D/'checked.json',rec)
    print('PASS hashes, charge conservation, timing, controls, two-order shares',rec)
    return rec
if __name__=='__main__':verify()
