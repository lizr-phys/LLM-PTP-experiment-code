"""Optional second worker, picks only untouched trailing samples before the primary reaches them."""
from profiles import *
def worker(front):
    spec=GRIDS[-1];seed=SEEDS[1]
    m,b,c,k=spec
    path=location(spec,seed,front)
    tag=name(spec,seed,front)
    if path.parent.exists():return
    if (U/'logs'/(tag+'.log')).exists():return
    head=name(spec,SEEDS[0],'dla')
    if (U/'logs'/(head+'.json')).exists():return
    argv=[sys.executable,'-B',str(HERE/'profiles.py'),front,'--model',m,'--samples','2','--seed',str(seed),'--shape',f'{b}:{c}:{k}','--output',str(path.parent)]
    t=time.monotonic()
    print('start',tag,time.time(),flush=True)
    with (U/'logs'/(tag+'.log')).open('x') as log:
        a=subprocess.run(argv,cwd=T,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    meta=dict(argv=argv,exit=a.returncode,wall_s=time.monotonic()-t)
    (U/'logs'/(tag+'.json')).write_text(json.dumps(meta,indent=2))
    print('end',tag,meta,flush=True)
    assert not a.returncode
if __name__=='__main__':worker(sys.argv[1])
