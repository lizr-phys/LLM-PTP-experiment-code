"""Exact K pack timing. Use once per shape; keep complete timing evidence."""
from scan import *
from paise.hardware import Hardware
from paise.layout import Layout
def pack(b,c,k=1024):
    target=Q/'results'/f'pack-{b}-{c}-{k}.json'
    if not target.exists():
        hw=Hardware(T/'configs/hardware/gpu_trace_iccd_1000.json')
        t=time.time()
        layout=Layout(b*12,k,64,hw.pim['channels'],4)
        cost=hw.pack_cost(layout,b*768*2*(c-1))
        target.write_text(json.dumps(dict(b=b,c=c,k=k,ticks=cost.upper_ticks,detail=cost.trace,wall=time.time()-t)))
    return json.loads(target.read_text())['ticks']
if __name__=='__main__':
    for s in sys.argv[1:]:
        args=list(map(int,s.split(':')))
        print(*args,pack(*args),flush=True)
