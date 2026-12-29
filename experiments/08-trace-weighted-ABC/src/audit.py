"""Independent checks for both the Ubuntu source and the compressed Windows evidence."""
import itertools,gzip,csv,hashlib,math,sys,json,statistics
from pathlib import Path
from collections import Counter,defaultdict

Z=Path(__file__).resolve().parents[1];D=Z/'analysis';R=Z/'results'
MS=1200000000
def near(a,b,atol=1e-9):
    assert math.isclose(float(a),float(b),abs_tol=atol,rel_tol=1e-10),(a,b)
def js(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):
    if p.suffix=='.gz':opener=gzip.open
    else:opener=open
    with opener(p,'rt',newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def load(name):return read(D/(name+'.csv'))
def digest(data):return hashlib.sha256(data).hexdigest()
def check_archive():
    entries=js(Z/'checks/archive.json')
    for k,e in entries.items():
        p=(Z/k).resolve()
        assert p.is_relative_to(Z)
        data=p.read_bytes()
        assert len(data)==e['size'] and digest(data)==e['sha256'],k
        assert digest(gzip.decompress(data) if e.get('compressed_for_transfer') else data)==e['source_sha256'],k
    print('SHA-256 verified',len(entries),'files')
def summarize():
    out={}
    for model in ('gpt2_small','llama2_7b'):
        for case in ('primary','whole_supported'):
            allrows=[]
            for tag in ('code','conv','pooled'):
                if tag!='pooled':
                    x=read(R/'requests'/f'{case}-{model}-{tag}.csv.gz')
                    assert len({r['rid'] for r in x})==len(x)
                    allrows.extend(x)
                else:x=allrows
                v,=[r for r in load('expectation') if (r['trace'],r['case'],r['model'])==(tag,case,model)]
                assert int(v['requests'])==len(x)
                for r in x:
                    assert int(r['steps'])==(int(r['original_output']) if case=='whole_supported' else min(int(r['original_output']),32))
                    assert int(r['context'])<=int(r['c'])<=1024-int(r['steps'])+1
                    assert 0<=int(r['batch_wait'])<=10*MS
                    for j in '01':
                        assert int(r['arrival'+j])==int(r['service'+j])+int(r['queue'+j])+int(r['batch_wait'])
                        assert int(r['service'+j])==int(r['prefix'])+int(r['decode'+j])
                for k in ('decode','service','arrival'):
                    a=sorted(int(r[k+'0']) for r in x)
                    b=sorted(int(r[k+'1']) for r in x)
                    for measure,m in [('mean',statistics.mean),('p95',lambda t:t[math.ceil(.95*len(t))-1]),('p99',lambda t:t[math.ceil(.99*len(t))-1])]:
                        left,right=m(a),m(b)
                        near(v[k+'_'+measure+'_off_ms'],left/MS)
                        near(v[k+'_'+measure+'_on_ms'],right/MS)
                        near(v[k+'_'+measure+'_reduction_pct'],100*(left-right)/left,1e-10)
                assert int(v['switched_requests'])==sum(int(r['switched'])>0 for r in x)
                assert int(v['contended_requests'])==sum(int(r['extra1'])>0 for r in x)
                if case=='primary':
                    w=[r for r in load('weights') if r['trace']==tag and r['model']==model]
                    near(sum(float(t['p']) for t in w),1)
                    near(sum(float(t['weighted_saved_us']) for t in w),v['decode_saved_us'])
                    if tag=='pooled':
                        out[model]={'eligible':len(x),'switches':int(v['switched_requests']),'peak_peers':int(v['max_peers']),'mean_reduction_pct':float(v['decode_mean_reduction_pct'])}
                        assert sum(int(q['requests']) for q in load('blocks') if q['model']==model)==len(x)
    for l in load('link-budget')+load('population-link'):
        assert int(l['peer_offered_ticks'])==sum(int(l[k]) for k in ('peer_served_concurrently','peer_served_outside','remaining'))
    for r in load('coverage'):
        assert int(r['original'])==int(r['outside_time'])+int(r['outside_buckets'])+int(r['target'])
        assert int(r['target'])==sum(i*int(r[f'size{i}']) for i in (1,2,4))
    return out
def shapley(inputs,results,key):
    for tag in set(r[key] for r in results):
        arms=[r for r in inputs if r[key]==tag]
        assert len(arms)==8
        data=[r for r in results if r[key]==tag]
        for boundary in set(r['boundary'] for r in data):
            m=boundary if boundary.endswith('_ms') else boundary+'_ms'
            t={int(r['arm'][-3:],2):float(r[m]) for r in arms}
            assert set(t)==set(range(8))
            for measure in ('latency_ms','speedup_minus_one'):
                v={j:t[0]-t[j] if measure=='latency_ms' else t[0]/t[j]-1 for j in t}
                # Independent reconstruction from all nonempty coalition dividends.
                div={}
                for x in range(8):div[x]=v[x]-sum(y for i,y in div.items() if i & x==i)
                sums=[]
                for i,name in zip((4,2,1),'ABC'):
                    row,=[r for r in data if r['metric']==measure and r['mechanism']==name and r['boundary']==boundary]
                    phi=sum(y/x.bit_count() for x,y in div.items() if x&i)
                    near(phi,row['contribution'],1e-12)
                    near(v[7],row['total_gain'],1e-12)
                    if abs(v[7])>1e-12:
                        near(row['share_pct'],100*phi/v[7],1e-6)
                        sums.append(float(row['share_pct']))
                    else:assert row['share_pct']==''
                if sums:near(sum(sums),100,1e-6)
def native():
    count=0
    for arm in load('arms')+load('hybrid-arms'):
        p=R/arm['label']
        stats=js(p/'end.json');t=stats['timing']
        f=p/'operators.csv'
        rows=read(f if f.is_file() else p/'operators.csv.gz')
        cur=0;d=0;check=0
        for e in rows:
            assert int(e['start_tick'])==cur
            cur+=int(e['duration_ticks'])
            assert int(e['end_tick'])==cur
            if e['phase']=='decode':
                d+=int(e['duration_ticks']);check+=e['name']=='as.kernel'
        assert cur==t['end_tick'] and d==t['simulated_ticks'] and check==stats['checked_PIM']
        near(arm['decode_ms'],d/MS);near(arm['request_ms'],cur/MS)
        count+=check
        if f.is_file():
            assert digest((p/'logits.npy').read_bytes())==stats['logits_sha256']
    return count
def verify_mixture():
    raw=load('factorial-inputs')
    for x in load('burst-sensitivity')+load('burst-thresholds'):
        bd=x['boundary']
        def time(arm,p):
            t={r['scenario']:float(r[bd]) for r in raw if r['arm'][-3:]==arm and r['scenario'].startswith('native-896-')}
            return (1-p)*t['native-896-idle']+p*t['native-896-16x512MiB']
        def delta(p):return 100*(1-time('111',p)/time('101',p))
        if 'synthetic_probability' in x:
            p=float(x['synthetic_probability'])
            near(x['B_reduction_pct'],delta(p))
            for field,key in [('off_ms','101'),('on_ms','111')]:near(x[field],time(key,p))
            near(x['speedup'],time('000',p)/time('111',p))
            for kind in ('time','speedup'):
                label='latency' if kind=='time' else kind
                near(sum(float(x[f'{label}_{q}_share_pct']) for q in 'ABC'),100,1e-6)
        elif x['feasible']=='True':
            p=float(x['min_burst_share_pct'])/100
            if p>0:near(delta(p),x['goal_pct'])
            else:assert delta(0)>=float(x['goal_pct'])-1e-10
        else:assert max(delta(0),delta(1))<float(x['goal_pct'])
def verify():
    assert __debug__
    offline=(Z/'checks/archive.json').exists()
    if offline:check_archive()
    else:
        for file,expected in js(Z/'checks/timing-sources.json').items():
            assert digest((Z.parents[1]/file).read_bytes())==expected,file
    status=summarize()
    shapley(load('factorial-inputs'),load('contributions'),'scenario')
    shapley(load('population-cells'),load('population-shares'),'trace')
    shapley(load('hybrid-cells'),load('hybrid-shares'),'trace')
    from importlib import import_module
    sys.path.insert(0,str(Z/'src'))
    tables=import_module('overview')
    for name,generated in [('ABC-summary',tables.totals()),('B-summary',tables.benefit()),('switch-bound',import_module('bounds').bound())]:
        assert load(name)==[{k:str(v) for k,v in r.items()} for r in generated],name
    for tag in ['suite0','suite1','verify','share','probes','scenarios','collect','sim','model','joint','blocks','bounds','queue_load','pair','pair_dla','verify_pair','hybrid','overview','traffic','dla_hold','dla_prior']:
        assert (Z/'logs'/(tag+'.exit')).read_text().strip()=='0',tag
    assert all(int(p.read_text())==0 for p in (Z/'logs').glob('*.exit'))
    assert sum(int(v['checks']) for v in load('profiles'))==176
    cells=load('population-cells')
    for t in ['code','conv','pooled']:
        for x in ('00','01','10','11'):
            u,w=sorted((r for r in cells if r['trace']==t and r['arm'][3:5]==x),key=lambda r:r['arm'])
            assert u['decode_ms']==w['decode_ms']
        for A,tag in [('0','dla'),('1','primary')]:
            xx=[]
            for tr in (['code','conv'] if t=='pooled' else [t]):
                xx.extend(read(R/'requests'/f'{tag}-gpt2_small-{tr}.csv.gz'))
            for B in ('0','1'):
                for k in ('decode','service','arrival'):
                    x,=[r for r in cells if r['trace']==t and r['arm']=='ABC'+A+B+'0']
                    near(x[k+'_ms'],sum(int(z[k+B]) for z in xx)/len(xx)/MS)
    qs=load('queue-sensitivity')
    assert len(qs)==36
    for v in load('B-summary'):
        data=[x for x in qs if (x['trace'],x['model'])==(v['trace'],v['model'])]
        for step in ['1','2','4']:
            x,=[t for t in data if t['stride']==step and t['subset']=='all']
            y,=[t for t in data if t['stride']==step and t['subset']=='both_complete_in_window']
            assert x['requests']==v['requests']
            assert int(y['requests'])+int(x['ends_past_window'])==int(x['requests'])
            if step=='1':
                assert x['contended']==v['contended'] and x['switched']==v['rerouted']
                near(x['decode_reduction_pct'],v['decode_mean_reduction_pct'])
    times=load('hybrid-support')
    assert len(times)==48 and all(int(r['extra_link_ticks'])==0 for r in times)
    for tag in ['code','conv','pooled']:
        for a in '01':
            for b in '01':
                raw=[]
                for t in (['code','conv'] if tag=='pooled' else [tag]):
                    raw+=read(R/'requests'/f'primary-gpt2_small-{t}.csv.gz')
                changed=[r for r in times if r['A']==a and r['B']==b and (r['trace']==tag or tag=='pooled')]
                assert len(changed)==sum(int(r['on_pim'])>0 for r in raw)
                z=sum(int(r['decode0']) for r in raw if not int(r['on_pim']))+sum(int(r['decode_ticks']) for r in changed)
                for c in '01':
                    row,=[r for r in load('hybrid-cells') if r['trace']==tag and r['arm']=='ABC'+a+b+c]
                    near(row['decode_ms'],z/len(raw)/MS)
    verify_mixture()
    count=native()
    assert count==4608,count
    status['native_AS_checks']=count
    status['factorial_rows']=len(load('factorial-inputs'))
    status['status']='passed'
    if not offline and '--readonly' not in sys.argv:(D/'checked.json').write_text(json.dumps(status,indent=2)+'\n')
    else:assert js(D/'checked.json')==status
    print('Verified timing, tails, link conservation, gate eligibility, factorial shares and native checks',status)
if __name__=='__main__':verify()
