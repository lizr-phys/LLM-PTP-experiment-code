"""Pilot measurements on the original HBM2-PIM backend. No test feedback is used."""
import sys, subprocess, os, time, csv, json, statistics as st
from pathlib import Path
Q=Path(__file__).resolve().parents[1]
T=Q.parents[1]
J=T/'results/journal-opt-20261215'
PY=sys.executable
def sample(b,c,seed=62024,k=1024):
    label=f'p{b}-{c}-{k}-{seed}'
    out=Q/'results'/label
    sub=out/f'b{b}-c{c}-k{k}'
    t=time.time()
    if not (sub/'summary.json').exists():
        argv=[PY,'-B',str(J/'src/profiles.py'),'atu_forward','--model','gpt2_small','--samples','2','--seed',str(seed),'--shape',f'{b}:{c}:{k}','--output',str(out)]
        with (Q/'logs'/(label+'.log')).open('x') as f:
            r=subprocess.run(argv,cwd=T,stdout=f,stderr=subprocess.STDOUT)
        (Q/'logs'/(label+'.json')).write_text(json.dumps(dict(argv=argv,rc=r.returncode,sec=time.time()-t)))
        r.check_returncode()
    data=json.loads((sub/'summary.json').read_text())
    assert data['status']=='passed' and data['numerical_checks']==4
    rows=[r for r in csv.DictReader((sub/'native.csv').open()) if r['operator']=='AS']
    def val(x):return round(st.median(int(i[x]) for i in rows))
    G=val('gpu_ticks');P=val('pim_ticks')+val('kv_mirror_ticks')
    I=data['initialization']['AS']
    # screening only, confirm shortlisted shapes with exact SIMT packing
    setup=I['transfer']+I['dla']
    gap=(1024-c)*(G-P)-setup
    print(b,c,k,G,P,I['transfer'],I['dla'],round(1+12*gap/P,3),round(time.time()-t,2),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:sample(*map(int,s.split(':')))
