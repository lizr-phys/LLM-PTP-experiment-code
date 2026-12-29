"""Extend the archived native conductor without writing to baseline sources."""
import sys, os, hashlib, json, inspect
from pathlib import Path
HERE=Path(__file__).resolve(); U=HERE.parents[1]; TOP=U.parents[1]
sys.path.insert(0,str(TOP/'src'))
import paise.feedback_link_study as ls
from paise.c_key_migration import ResidentKeyStudyExecutor
from paise.active_study import ActiveStudyExecutor
from paise.study_backend import StudyBackend
import numpy as np
B=ls.FeedbackLinkStudyExecutor
def sub(s,x,y):
    assert s.count(x)==1,(x,s.count(x))
    return s.replace(x,y)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def launch(arm,n,steps,tag):
    assert n in (0,4,8,16) and arm in ('B0','B1','B2','B3','Bmid')
    assert steps in (16,32)
    out=U/'results'/tag; assert out.parent==U/'results' and not out.exists()
    script=TOP/'scripts/run_active_paise.py'
    anc=TOP/'results/reproduction-active-output-20261117'
    base=next((anc/'gpu-longer').glob('2026*'))
    lib=TOP/'results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so'
    def traffic(mode):
        d=peer(mode)
        if n==8:
            d.update(peer_count=8,bytes_per_peer=1024**3,shape_label='16-layer shard, two per snapshot')
            d['tensor_geometry']['layers']=16
        assert d['peer_count']==n and (not n or n*d['bytes_per_peer']==8*1024**3)
        return d
    peer=ls.peer_workload;ls.peer_workload=traffic
    src=script.read_text()
    src=sub(src,'args.feedback not in ("static", "resident_scoped_subtract")','args.feedback not in ("static", "resident_scoped_subtract", "algorithm1_subtract")')
    if arm=='B1':
        B._dispatch=ActiveStudyExecutor._dispatch
    if arm in ('B2','Bmid'):
        import textwrap
        code=textwrap.dedent(inspect.getsource(B._dispatch))
        code=sub(code,'probe = score <= 0 and self.gpu_since_sample.get(key,0) >= self.feedback_window','probe = False')
        if arm=='Bmid':
            code=sub(code,' - profile["common_kv_ticks"]','')
            code=sub(code,'observed = self.backend.now()-begin','observed = self.backend.now()-begin+self.mirror_ticks.get(key,0)')
        box={};exec(code,vars(ls),box);B._dispatch=box['_dispatch']
    mode={0:'idle',4:'peer_export',8:'peer_export_sharded',16:'peer_export_sharded'}[n]
    rule={'B0':'static','B1':'algorithm1_subtract'}.get(arm,'resident_scoped_subtract')
    args=[str(script),'--plan',str(anc/'longer-plan.json'),'--source',str(base),'--probe',str(anc/'forwarding-s768'),'--library',str(lib),'--steps',str(steps),'--variant','auto','--frontend','atu_forward','--output-path','active','--key-layout','migrate','--key-copy-policy','fill-idle','--copy-overlap','gpu-tail','--feedback-window','8','--feedback-smoothing','0.8','--feedback',rule,'--return-study',mode,'--output',str(out)]
    (U/'logs'/(tag+'.json')).write_text(json.dumps(dict(arm=arm,peers=n,steps=steps,argv=args,overlay_sha256=sha(HERE),base_sha256=sha(script),link_sha256=sha(Path(ls.__file__)),lib_sha256=sha(lib),scope='pinned GPU input history, full GPT-2-small, native PIM + architectural GPU'),indent=2))
    sys.argv=args
    exec(compile(src,str(script),'exec'),dict(__file__=str(script),__name__='__main__'))
if __name__=='__main__':launch(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
