"""Collect paired held-out single-layer, fixed-length HBM2 profiles. No model weights are inferred."""
from shared import *
import subprocess,time
SC=T/'results/scheduling-scale-20261122-3B8ksf'
SA=T/'results/scheduling-scalability-heatmap-20261125'
LIB=G/'fast-host-build/libpaise_study.so'
PROF=SC/'native-profile.py'
GRIDS=[('gpt2_small',1,128,1024),('gpt2_small',4,128,1024),('gpt2_small',8,128,1024),
       ('gpt2_small',16,128,1024),('llama2_7b',2,256,512),('gpt2_small',1,512,1024),
       ('gpt2_small',4,512,1024),('gpt2_small',8,512,1024),('gpt2_small',8,768,1024),
       ('gpt2_small',16,512,1024),('llama2_7b',2,1024,2048),('llama2_7b',8,256,512),
       ('llama2_7b',8,1024,2048)]
SEEDS=(62024,88731)
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def child(front,argv):
    s=PROF.read_text()
    s=sub(s,'LIBRARY = ROOT / "build/active-remap/libpaise_study.so"','LIBRARY = Path('+repr(str(LIB))+')')
    if front=='dla':
        s=sub(s,'frontend="atu_forward"','frontend="dla"')
        s=sub(s,'stats.gpu(name+".map", "atu_setup", 0, exe.atu.install_cost([layout]))','pass  # software path installs no ATU')
        s=sub(s,'GPU/ATU','GPU/DLA')
    s=sub(s,'scope="One layer','frontend='+repr(front)+',scope="One layer')
    sys.argv=[str(PROF)]+argv
    exec(compile(s,str(PROF),'exec'),dict(__file__=str(PROF),__name__='__main__'))
def name(spec,seed,front):
    m,b,c,k=spec;return f'{m}-b{b}-c{c}-k{k}-{seed}-{front}'
def location(spec,seed,front):
    m,b,c,k=spec
    stem=f'b{b}-c{c}-k{k}'
    if front=='atu_forward':
        for z in [SA/'samples'/f'{m}-b{b}-c{c}-seed{seed}',SC/('native-'+('gpt' if m=='gpt2_small' else 'llama')+('' if seed==62024 else '-holdout'))]:
            p=z/stem
            if (p/'summary.json').exists():
                a=json.loads((p/'summary.json').read_text())
                if a['status']=='passed' and a['model']==m and a['seed']==seed and a['samples']==2:return p
    return U/'results/profiles'/name(spec,seed,front)/stem
def queue():
    prefix=U/'results/profiles';prefix.mkdir(exist_ok=True)
    audit=U/'checks/profile-queue.json'
    rec=dict(grid=GRIDS,seeds=SEEDS,sha_profiler=sha(PROF),sha_library=sha(LIB),sha_collector=sha(__file__),samples=2)
    if audit.exists():assert json.loads(audit.read_text())==json.loads(json.dumps(rec))
    else:audit.write_text(json.dumps(rec,indent=2))
    for spec in GRIDS:
        m,b,c,k=spec
        for seed in SEEDS:
            for front in ('dla','atu_forward'):
                path=location(spec,seed,front); tag=name(spec,seed,front)
                if (path/'summary.json').exists():
                    print('reusing',tag,flush=True);continue
                if path.parent.exists():
                    print('incomplete',tag,flush=True);continue
                def available():return int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])
                while available()<(2450000 if m=='llama2_7b' and b>=8 else 1320000):time.sleep(8)
                argv=[sys.executable,'-B',str(HERE/'profiles.py'),front,'--model',m,'--samples','2','--seed',str(seed),'--shape',f'{b}:{c}:{k}','--output',str(path.parent)]
                print('start',tag,time.time(),flush=True)
                t=time.monotonic()
                with (U/'logs'/(tag+'.log')).open('x') as log:
                    a=subprocess.run(argv,cwd=T,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
                meta=dict(argv=argv,exit=a.returncode,wall_s=time.monotonic()-t)
                (U/'logs'/(tag+'.json')).write_text(json.dumps(meta,indent=2))
                print('end',tag,meta['wall_s'],meta['exit'],flush=True)
                if a.returncode:break
if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1],sys.argv[2:])
    else:queue()
