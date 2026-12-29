"""Compute exact standalone initial K/V packing costs on the frozen SIMT trace model."""
from horizontal import *
from admission import layout_for
def run():
    target=U/'results'/'pack';target.mkdir(exist_ok=True)
    machine=r.Hardware(r.HARDWARE)
    scope=[GRIDS[i] for i in ((12,) if sys.argv[-1]=='large' else (0,1,2,3,5,6,7,10,11))]
    for m,b,c,k in scope:
        for op in ('AS','AV'):
            while int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1]) < 1640000:time.sleep(10)
            path=target/f'{m}-{b}-{c}-{k}-{op}.json'
            if path.exists():continue
            t=time.monotonic();spec=r.SPECS[m]
            layout=layout_for(op,spec,machine,b,k)
            source=b*spec.hidden*(c-1)*2
            print('start',path.name,flush=True)
            entry=machine.pack_cost(layout,source)
            report=dict(ticks=entry.upper_ticks,source=source,wall_s=time.monotonic()-t,model=m,batch=b,context=c,cap=k,operator=op,
                trace_sha256=sha(T/'src/paise/dla_trace.py'),hardware_sha256=sha(r.HARDWARE),detail=entry.trace)
            path.write_text(json.dumps(report,indent=2))
            print('end',path.name,entry.upper_ticks,report['wall_s'],flush=True)
if __name__=='__main__':run()
