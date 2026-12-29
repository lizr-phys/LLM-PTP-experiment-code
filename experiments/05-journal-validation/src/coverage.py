"""Finish the B x C rectangle at the reference C=768 without dropping GPU-only decisions."""
from profiles import *
ADDITIONAL=[('gpt2_small',b,768,1024) for b in (1,4,16)]
ALL=GRIDS+ADDITIONAL
def run():
    from packing import layout_for, r
    machine=r.Hardware(r.HARDWARE)
    for spec in ADDITIONAL:
        m,b,c,k=spec
        for seed in SEEDS:
            for front in ('dla','atu_forward'):
                path=location(spec,seed,front); tag=name(spec,seed,front)
                if (path/'summary.json').exists():continue
                assert not path.parent.exists()
                while int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])<1150000:time.sleep(5)
                argv=[sys.executable,'-B',str(HERE/'profiles.py'),front,'--model',m,'--samples','2','--seed',str(seed),'--shape',f'{b}:{c}:{k}','--output',str(path.parent)]
                print('start',tag,time.time(),flush=True)
                t=time.monotonic()
                with (U/'logs'/(tag+'.log')).open('x') as log:
                    a=subprocess.run(argv,cwd=T,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
                meta=dict(argv=argv,exit=a.returncode,wall_s=time.monotonic()-t)
                (U/'logs'/(tag+'.json')).write_text(json.dumps(meta,indent=2))
                print('end',tag,meta['wall_s'],meta['exit'],flush=True)
                assert a.returncode==0
        for op in ('AS','AV'):
            path=U/'results/pack'/f'{m}-{b}-{c}-{k}-{op}.json'
            if path.exists():continue
            t=time.monotonic();model=r.SPECS[m]
            layout=layout_for(op,model,machine,b,k)
            source=b*model.hidden*(c-1)*2
            print('start',path.name,flush=True)
            entry=machine.pack_cost(layout,source)
            report=dict(ticks=entry.upper_ticks,source=source,wall_s=time.monotonic()-t,model=m,batch=b,context=c,cap=k,operator=op,
                trace_sha256=sha(T/'src/paise/dla_trace.py'),hardware_sha256=sha(r.HARDWARE),detail=entry.trace)
            path.write_text(json.dumps(report,indent=2))
            print('end',path.name,report['wall_s'],flush=True)
if __name__=='__main__':run()
