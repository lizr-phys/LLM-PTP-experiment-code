"""Fail closed on incomplete grids, mismatched clocks/histories or missing branches."""
from shared import *
from profiles import PROF,LIB,SC,location,SEEDS
from horizontal import GRIDS
import subprocess
def check():
    entries=[]
    def verify(key,ok,count):
        assert ok,key
        entries.append(dict(check=key,n=count))
    for file in HERE.glob('*.py'):compile(file.read_text(),str(file),'exec')
    git=lambda *args:subprocess.check_output(['git',*args],cwd=T,text=True)
    head=git('rev-parse','HEAD')
    verify('source commit unchanged',head==(U/'checks/source-head.txt').read_text(),1)
    before=(U/'checks/original-status.txt').read_text()
    status=git('status','--porcelain','--untracked-files=no')
    verify('existing tracked paths unchanged',status==before,len(before.splitlines()))
    verify('initial logs present',all((U/'logs'/(x+'.log')).is_file() for x in ('profiles','convergence','feedback','natural','factorial','horizontal','gate_native','area')),8)
    i=read(D/'iteration-qa.json')
    verify('original convergence reproduced',i['historical']==504 and i['historical_exact']==478,504)
    verify('controlled grid',len(table(D/'iteration-sensitivity.csv'))==1728 and i['grid']==1728,1728)
    v=table(D/'iteration-empirical-start.csv')
    verify('natural initialization cases',len(v)==144 and all(int(x['validation_calls'])==72 for x in v),len(v))
    verify('fixed-placement load prediction rows',len(table(D/'iteration-load-errors.csv'))==768,768)
    verify('A sensitivity',len(table(D/'A-parameter-sweep.csv'))==60,60)
    verify('A ingress and return boundaries',len(table(D/'A-timing-boundaries.csv'))==12,12)
    ar=table(D/'A-cacti.csv')
    verify('CACTI separate ports',len(ar)==3 and all(float(x['tile_area_mm2'])>0 for x in ar),3)
    for n in [1,2,4]:
        p=U/'results/area'/f'tile-32KiB-p{n}.txt'
        text=p.read_text()
        assert f'Read/write Ports: {n}' in text and 'Technology size (nm): 32' in text and 'Cache size                    : 32768' in text
    import itertools
    ledger=table(D/'ABC-8-arms.csv')
    verify('ABC matched 8 cells',{q['arm'] for q in ledger}=={'ABC'+''.join(a) for a in itertools.product('01',repeat=3)},8)
    effects=table(D/'ABC-12-effects.csv')
    for q in effects:
        a,b=[next(x for x in ledger if x['arm']==q[k]) for k in ('off','on')]
        assert sum(x!=y for x,y in zip(q['off'],q['on']))==1
        assert math.isclose(sum(float(v) for k,v in q.items() if k.endswith('_saving_us') and k!='decode_saving_us'),float(q['decode_saving_us']),abs_tol=1e-7)
        assert math.isclose((float(a['decode_ms'])-float(b['decode_ms']))*1000,float(q['decode_saving_us']),abs_tol=1e-7)
    verify('12 single switch effects',len(effects)==12,len(effects))
    for tag in ('B1-16-16','B0-8-16','B3-8-16'):
        p=U/'results'/tag
        result=complete(p)
        meta=read(U/'logs'/(tag+'.json'))
        verify(tag+' full native run',result['timing']['tick_hz']==HZ and meta['lib_sha256']==sha(LIB) and meta['overlay_sha256']==sha(HERE/'native.py') and
               read(p/'key-remap-validation.json')['verified_layers']==12 and len(table(p/'tokens.csv'))==16 and (p/'numerical.npz').stat().st_size>0,16)
    q=table(D/'B-paired.csv')
    verify('B native comparisons',not read(D/'B-qa.json')['pending'] and len(q)==7,7)
    verify('B layer and token pairs',len(table(D/'B-numerics.csv'))==5,5)
    c=table(D/'C-native-contrasts.csv')
    valid=[v for v in c if v['arm']=='detector' and v['R']=='64']
    verify('C online controls',len(valid)==11 and any(x['trigger'] for x in valid) and any(not x['trigger'] for x in valid),len(valid))
    for (b,ct,k,h),rows in groups(table(D/'C-native-cells.csv'),'B','C','K','R').items():
        assert {v['arm'] for v in rows}>={'fixed','detector'}
        for v in rows:assert abs(sum(float(v[s]) for s in ['prep_us','service_us','gate_us','serialized_copy_us'])-float(v['total_us']))<1.e-7
    meta=read(D/'horizontal-qa.json')
    assert not meta['pending'],meta['pending']
    a=table(D/'horizontal-paired-profiles.csv')
    for spec in GRIDS:
        for seed in SEEDS:
            for front in ('dla','atu_forward'):
                p=location(spec,seed,front)
                if p.is_relative_to(U):
                    rec=read(U/'logs'/(p.parent.name+'.json'))
                    assert rec['exit']==0 and rec['wall_s']>0
    verify('HBM2 operator samples',len(a)==80 and meta['checks']==320,len(a))
    g=table(D/'horizontal-replay.csv')
    for shape,rows in groups(g,'model','B','C','R').items():
        assert len(rows)==4 and len({x['prefill_ms'] for x in rows})==1
        assert {x['system'] for x in rows}=={'GPU','AttAcc-placement','AB-fixed-K','PAISE'}
        for x in rows:
            if not int(x['fits']):assert not x['request_ms']
            else:
                assert math.isclose(float(x['prefill_ms'])+float(x['init_ms'])+float(x['decode_ms']),float(x['request_ms']),abs_tol=1.e-7)
    verify('20 shapes x 5 lengths x 4 policies',len(g)==400,len(g))
    paired={(v['B'],v['C'],v['K'],v['model']) for v in g if v['R']=='32' and v['B'] in ('1','4') and v['C'] in ('128','512') and v['K']=='1024'}
    verify('2 models matched B1/4 C128/512 K1024 R32',len(paired)==8,8)
    verify('32 step diagnostic',len(table(D/'horizontal-idle-32.csv'))==64,64)
    v=table(D/'horizontal-anchor-check.csv')
    verify('anchor comparisons',len(v)==4 and abs(float(v[0]['decode_error_pct']))<1e-9 and abs(float(v[0]['request_error_pct']))<1e-9,4)
    for p in sorted(D.glob('*-evidence.json')):
        ev=read(p)
        for k,x in ev['sources'].items():assert sha(HERE/k)==x,k
        for k,x in ev['inputs'].items():
            if k.endswith('numerical.npz'):continue
            assert sha(T/k)==x,(p.name,k)
    verify('native library and matched scripts',sha(PROF)==read(U/'checks/profile-queue.json')['sha_profiler'] and sha(LIB)==read(U/'checks/profile-queue.json')['sha_library'],2)
    import numpy
    digest={str(f.relative_to(U)):sha(f) for f in sorted(HERE.glob('*')) if f.is_file()}
    info=dict(verified=entries,git=head.strip(),preexisting_tracked_changes=len(before.splitlines()),python=sys.version,numpy=numpy.__version__,platform=platform.platform(),
              source_hashes=digest,library_sha256=sha(LIB),hardware_sha256=sha(T/'configs/hardware/gpu_trace_iccd_1000.json'))
    dump('validated.json',info);print('passed',len(entries),'validation groups')
if __name__=='__main__':check()
