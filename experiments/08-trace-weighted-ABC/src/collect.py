"""Gather the missing matched timing samples; use the original native collector."""
from pathlib import Path
import sys, json, time, hashlib, csv, subprocess
Z=Path(__file__).resolve().parents[1]; T=Z.parents[1]; R=Z/'results'; D=Z/'analysis'
J=Z.parent/'journal-opt-20261215';P=Z.parent/'b-boundary-20261215';Q=Z.parent/'abc-joint-20261215'
sys.path.insert(0,str(J/'src'))
import horizontal as h
from admission import layout_for
G='gpt2_small'; L='llama2_7b'
BUCKETS={G:(128,512,768,896,960,992),L:(128,512)}
BS={G:(1,2,4),L:(1,4)}
GRID=[(m,b,c,1024) for m in (G,L) for b in BS[m] for c in BUCKETS[m]]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(path):return json.loads(path.read_text())
def dump(path,z):path.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def write(path,z):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,dict.fromkeys(k for row in z for k in row),lineterminator='\n')
        w.writeheader();w.writerows(z)
def find(spec,seed):
    m,b,c,k=spec
    if spec in h.GRIDS:
        p=h.location(spec,seed,'atu_forward')
        assert (p/'summary.json').exists(),p
        return p
    base=f'b{b}-c{c}-k{k}'
    for parent in (P,Q):
        p=parent/'results'/f'p{b}-{c}-{k}-{seed}'/base
        if (p/'summary.json').is_file() and js(p/'summary.json')['model']==m:return p
    return R/'profiles'/f'{m}-{b}-{c}-{seed}'/base
def packfile(spec,op):
    m,b,c,k=spec
    fn=f'{m}-{b}-{c}-{k}-{op}.json'
    p=J/'results/pack'/fn
    if p.is_file():return p
    if op=='AS' and m==G:
        for x in (P,Q):
            q=x/'results'/f'pack-{b}-{c}-{k}.json'
            if q.is_file():return q
    return R/'pack'/fn
def collect():
    ledger=[]
    for spec in GRID:
        m,b,c,k=spec
        for seed in (62024,88731):
            p=find(spec,seed)
            if not (p/'summary.json').is_file():
                p.parent.parent.mkdir(exist_ok=True)
                tag=p.parent.name
                argv=[sys.executable,'-B','-u',str(J/'src/profiles.py'),'atu_forward','--model',m,'--samples','2','--seed',str(seed),'--shape',f'{b}:{c}:{k}','--output',str(p.parent)]
                start=time.monotonic()
                print('collect',tag,flush=True)
                with (Z/'logs'/(tag+'.log')).open('x') as f:
                    cp=subprocess.run(argv,cwd=T,stdout=f,stderr=subprocess.STDOUT)
                dump(Z/'logs'/(tag+'.json'),dict(argv=argv,rc=cp.returncode,seconds=time.monotonic()-start))
                cp.check_returncode()
            v=js(p/'summary.json')
            assert (v['status'],v['model'],v['batch'],v['context'],v['capacity'],v['seed'],v['samples'],v['numerical_checks'],v.get('frontend','atu_forward'))==('passed',m,b,c,k,seed,2,4,'atu_forward')
            ledger.append(dict(model=m,b=b,c=c,k=k,seed=seed,path=str(p.relative_to(T)),sha256=sha(p/'native.csv'),metadata=sha(p/'summary.json'),input_sha256=v['input_sha256'],checks=4))
    write(D/'profiles.csv',ledger)
    (R/'pack').mkdir(exist_ok=True)
    hw=h.r.Hardware(h.r.HARDWARE)
    for spec in GRID:
        m,b,c,k=spec
        for op in ('AS','AV'):
            p=packfile(spec,op)
            if p.is_file():continue
            print('packing',p.name,flush=True)
            t=time.monotonic()
            layout=layout_for(op,h.r.SPECS[m],hw,b,k)
            source=b*h.r.SPECS[m].hidden*(c-1)*2
            entry=hw.pack_cost(layout,source)
            dump(p,dict(ticks=entry.upper_ticks,source=source,wall_s=time.monotonic()-t,model=m,batch=b,context=c,cap=k,operator=op,
                trace_sha256=sha(T/'src/paise/dla_trace.py'),hardware_sha256=sha(h.r.HARDWARE),detail=entry.trace))
    print('collection complete',len(ledger),flush=True)
if __name__=='__main__':collect()
