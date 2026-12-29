"""Frozen five-condition validation. One common calibration and a finite 8 GiB total export."""
from pathlib import Path
import sys
Z=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Z.parent/'abc-joint-20261215/src'))
from selection import *
assert Q==Z.parent/'abc-joint-20261215'
from datetime import datetime
import design
from paise.c_key_migration import ResidentKeyStudyExecutor
class Experiment(ResidentKeyStudyExecutor):
    # Explicitly inherit the normal static and Algorithm 1 code paths. No probes.
    def open_bus(self,peers,gb,offset):
        self.first=self.backend.now()+offset
        self.before=0
        self.return_rows=[]
        self.return_lane=SharedReturnLane(self.hw.tick_hz,self.hw.pim['cycle_ticks'],self.hw.gpu['gpu_pim_bandwidth_GBs'],
                  peers,design.shard(peers)[0],self.first)
        # One 32-byte unit of rounding at most. All shards cost the same number of cycles.
        assert sum(self.return_lane.solo_ticks(q) for q in design.shard(peers))==self.return_lane.initial
        assert sum(x.physical_bytes for x in self.layouts.values())+(gb if peers else 0)*2**30<=self.hw.pim['memory_mib']*2**20
    def return_link_start(self,prefix,layer,arrival,native_ticks,output_bytes):
        if self.phase!='decode':return arrival
        if arrival<self.first:
            assert self.return_lane.solo_ticks(output_bytes)==native_ticks
            self.before+=native_ticks
            # An export cannot interrupt an already transmitting packet.
            self.return_lane.start=self.return_lane.cursor=max(self.first,arrival+native_ticks)
            return arrival
        return FeedbackLinkStudyExecutor.return_link_start(self,prefix,layer,arrival,native_ticks,output_bytes)

def writecsv(p,rows):
    if not rows:return
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,sorted({key for r in rows for key in r}),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def run(a,workers,b=4,c=896,gb=8,nsteps=32,seed=88731,offset_ms=2):
    assert gb==8 and b==4 and c==896 and nsteps==32
    assert a in (0,1) and workers in (1,2,3,4)
    assert spec.layers==12 and spec.max_sequence==1024 and nsteps+c-1<=LIMIT<=spec.max_sequence
    t0=time.time()
    locked=design.js(Z/'checks/selection.json')
    for key,expected in locked['hashes'].items():assert sha(T/key)==expected,key
    desired=[(n,code) for n,code in locked['jobs'] if int(code[0])==a]
    def priority(v):
        n,code=v
        return (int(n in locked['uniform_extras']),int(code not in ('111','101')),n,-int(code,2))
    suite=[]
    for n,code in sorted(desired,key=priority):
        tag=design.name(n,code)
        if (Z/'results'/tag/'end.json').exists():
            assert (Z/'logs'/(tag+'.exit')).read_text().strip()=='0'
            print('already complete',tag,flush=True)
            continue
        suite.append((n,int(code[1]),int(code[2])))
    if not suite:return
    s=refname(b,c,seed)
    assert (s/'end.json').exists()
    ref=json.loads((s/'end.json').read_text())
    assert (b,c,seed)==(ref['b'],ref['c'],ref['seed']) and ref['steps']>=nsteps
    assert ref['prefix_hash']==sha(s/'prefix.npz') and ref['hardware_sha']==sha(HW)
    h=Hardware(HW)
    w=weights()
    assert ref['weights']==w.sha256
    cache=KVCache(spec,b,LIMIT)
    with np.load(s/'prefix.npz',allow_pickle=False) as z:
        cache.k[...,:c-1,:]=z['k'];cache.v[...,:c-1,:]=z['v'];prompt=z['prompt']
    cache.length=c-1
    assert np.array_equal(prompt,np.random.default_rng(seed).integers(0,spec.vocab,(b,c),dtype=np.int64))
    z=prior(b,c)
    assert Experiment._dispatch is ActiveStudyExecutor._dispatch
    assert Experiment.make_plan is ResidentKeyStudyExecutor.make_plan
    fingerprints=[T/'src/paise'/f'{p}.py' for p in ('active_study','c_key_migration','scheduler','feedback_rule_study','feedback_link_study','r2c2_feedback','model','paper','experiment','study_backend','hardware','statistics','active_output','atu_pipeline','atu_streaming','pretrained','layout','dla_trace')]
    dependencies=[*fingerprints,HW,T/h.pim['device_ini'],T/h.pim['system_ini'],LIB,O/'longer-plan.json',Z/'checks/design.txt',Z/'checks/selection.json',Z/'src/design.py',Z/'src/native.py',Z/'src/pilot.py',Q/'src/trial.py',Q/'src/reference.py',Q/'src/selection.py',s/'end.json',Q/'results'/f'd{b}-{c}-{LIMIT}-62024'/f'b{b}-c{c}-k{LIMIT}'/'native.csv',Q/'results'/f'pack-{b}-{c}-{LIMIT}.json']
    manifest=dict(profile=z,source=str(s),phase='frozen GPU common token history',weight_sha=w.sha256,
        c=c,b=b,steps=nsteps,seed=seed,calibration_seed=62024,window=8,smoothing=.8,KV='resident K, common shadow reservation',limit=LIMIT,model_max=spec.max_sequence,prior='shared DLA',frontend=('atu_forward' if a else 'dla'),arrival_ms=offset_ms,tick_hz=h.tick_hz,argv=sys.argv,numpy=np.__version__,python=sys.version,
        dependencies={str(p.relative_to(T)):sha(p) for p in dependencies},started=datetime.now().astimezone().isoformat())
    backend=StudyBackend(h,T,LIB)
    try:
        stats=Statistics(backend)
        exe=Experiment(replace(spec,max_sequence=LIMIT),h,backend,stats,'paise',b,c,offload_policy='auto',pim_kv_capacity=LIMIT,frontend=manifest['frontend'],
                       output_path='active',atu_parameters=BASE['atu_parameters'],native_profile=z,verify_pim=True,
                       feedback_rule='static',feedback_window=8,feedback_smoothing=.8,
                       key_layout='migrate',decode_steps=nsteps,copy_overlap='gpu-tail',copy_policy='fill-idle')
        model=Transformer(spec,seed,exe,weights=w)
        exe.set_phase('prefill')
        pref=ref['prefix_ticks']
        backend.elapse(pref)
        stats.record('prefill.checkpoint','gpu_compute',-1,0,pref)
        placement=exe.make_plan()
        assert all(exe.plan[l][ATTENTION[0]]=='pim' and exe.plan[l][ATTENTION[1]]=='gpu' for l in range(12))
        oracle=exact(b,c)
        assert abs(exe.static_scores[ATTENTION[0]]-oracle['static_ticks'])<.001
        print('static',oracle,'wall',time.time()-t0,flush=True)
        exe.initialize(model,cache)
        stats.start=backend.now()
        if suite:
            # Exact state clone immediately before decoding. No observations or decisions are shared.
            # Linux fork with one numerical thread; no files open for child results at this point.
            assert len(list(Path('/proc/self/task').iterdir()))==1
            assert not exe.feedback_states and not exe.feedback_rows and not exe.mirror_ticks
            sys.stdout.flush()
            pids={};statuses={}
            def reap():
                pid,code=os.wait()
                name=pids.pop(pid)
                statuses[name]=os.waitstatus_to_exitcode(code)
                (Z/'logs'/(name+'.exit')).write_text(str(statuses[name])+'\n')
                print('exit',name,statuses[name],flush=True)
            for peers,feedback,migrate in suite:
                label=design.name(peers,f'{a}{feedback}{migrate}')
                out=Z/'results'/label
                if out.exists():raise RuntimeError('refuse to replace '+label)
                while len(pids)>=workers+int(a and (Z/'logs/suite0.exit').is_file() and (Z/'logs/suite0.exit').read_text().strip()=='0' and workers<4):reap()
                pid=os.fork()
                if pid==0:
                    with (Z/'logs'/(label+'.log')).open('x') as childlog:
                        os.dup2(childlog.fileno(),1);os.dup2(childlog.fileno(),2)
                    break
                pids[pid]=label
                print('start',label,pid,flush=True)
            else:
                while pids:reap()
                assert all(code==0 for code in statuses.values()),statuses
                return
        out.mkdir()
        rule='algorithm1_subtract' if feedback else 'static'
        exe.feedback_rule=rule
        exe.migrate=bool(migrate)
        exe.proof['mode']='migrate' if migrate else 'fixed'
        dump(out/'manifest.json',dict(manifest,label=label,A=a,B=feedback,C=migrate,method=rule,peers=peers,bg_gib=gb,bytes_per_stream=design.shard(peers)))
        dump(out/'placement.json',placement)
        exe.open_bus(peers,gb,offset_ms*h.tick_hz//1000)
        token=prompt[:,-1:]
        generated=[];inputs=[];all_logits=[]
        run_start=time.time()
        print('init',stats.start-pref,run_start-t0,flush=True)
        for i in range(nsteps):
            exe.set_phase('decode',i)
            inputs.append(token[:,0].tolist())
            scores=model.forward(token,cache)[:,-1,:]
            exe.finish_decode_step(cache)
            assert cache.length==c+i and np.isfinite(scores).all()
            generated.append(np.argmax(scores,axis=-1).tolist())
            all_logits.append(scores.copy())
            token=np.array(ref['tokens'][i],np.int64)[:,None]
            print('step',i+1,backend.now()-stats.start,exe.pim_reference_checks,'wall',round(time.time()-run_start,1),flush=True)
        stats.end=backend.now()
        proof=exe.verify_key_layout(cache)
        assert proof['verified_layers']==12*migrate
        dump(out/'remap.json',proof)
        writecsv(out/'banks.csv',exe.bank_events)
        writecsv(out/'background.csv',exe.background_events)
        workload=check_decode_workload(exe.calls,spec,nsteps,c,b)
        timing=stats.finish(out)
        charged=sum(e['duration_ticks'] for e in stats.events if e['category']=='link_contention')
        ledger=exe.return_lane.summary(stats.end)
        assert ledger['foreground_contention_ticks']==charged
        assert sum(e['duration_ticks'] for e in stats.events if e['name'].endswith('.link_return'))==exe.before+ledger['charged_native_ticks']
        assert sum(e['duration_ticks'] for e in stats.events)==stats.end
        assert charged>0 and ledger['peer_initial_ticks']==sum(map(design.service,design.shard(peers)))
        assert ledger['peer_remaining_ticks']>=0
        assert len(exe.feedback_rows)==(12*nsteps if feedback else 0)
        assert exe.pim_reference_checks+sum(r['resource']=='gpu' for r in exe.feedback_rows)==nsteps*12
        writecsv(out/'feedback.csv',exe.feedback_rows)
        writecsv(out/'transfers.csv',exe.return_rows)
        logits=np.array(all_logits)
        np.save(out/'logits.npy',logits,allow_pickle=False)
        dump(out/'end.json',dict(timing=timing,workload=workload,input_tokens=inputs,tokens=generated,checked_PIM=exe.pim_reference_checks,
            prefill_ticks=pref,init_ticks=stats.start-pref,ledger=ledger,before=exe.before,eta_threshold=oracle['eta'],
            logits_sha256=sha(out/'logits.npy'),logits_dtype=str(logits.dtype),wall_seconds=time.time()-run_start))
        print('passed',label,time.time()-run_start,flush=True)
    finally:backend.close()
if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]))
