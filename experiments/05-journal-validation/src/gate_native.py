"""Online gate on actual one-layer HBM2 K writes with no attention traffic, all copy costs serialized."""
from mechanisms import *
from profiles import LIB
from paise.c_key_migration import RemappedKeyLayout,slot_words
from paise.study_backend import StudyBackend
import subprocess,time
ROOT=U/'results'/'gate'
CASES=[(8,768,1024),(1,768,1024),(4,768,1024),(16,768,1024),(8,128,1024),
       (8,512,1024),(8,800,1024),(8,960,1024),(4,128,256),(8,128,256),(8,256,512)]
def sample(b,c,cap,arm):
    seed=88731
    rng=np.random.default_rng(seed)
    steps=64;name='0.attention_scores'
    machine=Hardware(T/'configs/hardware/gpu_trace_iccd_1000.json')
    a=AtuRequestPipeline(machine,read(FULL/'manifest.json')['workload']['atu_parameters'])
    x=Layout(b*12,cap,64,64,4)
    logical=np.zeros((b*12,cap,64),dtype=np.float16)
    logical[:,:c-1,:]=(rng.standard_normal((b*12,c-1,64),dtype=np.float32)*.125).astype(np.float16)
    payload=(rng.standard_normal((steps,b*12,64),dtype=np.float32)*.125).astype(np.float16)
    assert c+steps-1<=cap
    x.pack(logical)
    digest=hashlib.sha256(logical.tobytes()+payload.tobytes()).hexdigest()
    try:swaps,_,_=key_slots(x,c,steps);reason=''
    except ValueError as e:swaps=[];reason=str(e)
    gate=Gate();moving=False;verified=set();log=[];trigger=None;counter_trigger=None
    backend=StudyBackend(machine,T,LIB)
    try:
        backend.load(name,x)
        for t,row in enumerate(payload,1):
            pos=c+t-2
            words,masks,values=x.k_update(pos,row)
            assert all(int(s)==65535 for s in masks)
            logical[:,pos,:]=row;verified.update(words)
            prep=a.update_cost(words,row)
            start=backend.now();backend.elapse(math.ceil(prep.upper_ticks/a.cycle_ticks)*a.cycle_ticks)
            backend.reset_bank_counts();begin=backend.now()
            backend.update(name,words,masks,values)
            end=backend.now();counts=backend.bank_counts()
            writes=counts[...,1].sum(axis=1)
            assert int(writes.sum())==len(words) and int(counts[...,0].sum())==0
            ratio=int(writes.max())*64/len(words);conflict=int(counts[...,3].sum())/len(words)
            before=moving
            control=0;copy=0
            if arm=='detector' and swaps and not moving:
                # One modeled read/compare per completed step. No bank visibility before this point.
                control=machine.cost(24,8,5,1,descriptor=True).upper_ticks
                backend.elapse(control)
                counter_trigger=gate.update(ratio,conflict)
            decide=(arm=='forced' and t==4) or (arm=='detector' and counter_trigger==t)
            if swaps and not moving and decide:
                assert pos>=c and (pos//64)==(c//64)
                trigger=t;live=pos-c+1
                src_words,dst_words=slot_words(swaps,live,x.physical_cols//16)
                assert not np.any(x.image.view(np.uint16).reshape(-1,16)[dst_words])
                t0=backend.now()
                backend.copy_words(name,src_words,dst_words)
                backend.clear_words(name,src_words)
                x=RemappedKeyLayout(x,swaps,live)
                backend.elapse(machine.pim['cycle_ticks'])
                copy=backend.now()-t0
                verified.update(map(int,dst_words));verified.update(map(int,src_words))
                moving=True
            assert backend.now()-start==end-start+control+copy
            log.append(dict(step=t,active_before=int(before),writes=len(words),peak=int(writes.max()),row_conflicts=int(counts[...,3].sum()),
                       peak_over_mean=ratio,conflicts_per_write=conflict,service_ticks=end-begin,prep_ticks=begin-start,
                       gate_ticks=control,copy_clear_publish_ticks=copy,total_ticks=backend.now()-start))
        # Verify all touched physical words, including all cleared slots. Verification excluded from timings.
        expected=x.image.view(np.uint16).reshape(-1,16)
        check=sorted(verified)
        for offset in range(0,len(check),4096):
            targets=check[offset:offset+4096]
            assert np.array_equal(backend.read_words(name,targets),expected[targets])
        assert np.array_equal(x.unpack(),logical)
        result=dict(seed=seed,B=b,C=c,K=cap,arm=arm,eligible=int(bool(swaps)),reason=reason,
            trigger=trigger,verified_words=len(verified),input_sha256=digest,logical_sha256=hashlib.sha256(logical.tobytes()).hexdigest(),steps=log)
        return result
    finally:backend.close()
def run():
    ROOT.mkdir(exist_ok=True)
    cells=[];pairs=[]
    for b,c,k in CASES:
        trial=[]
        for arm in ('fixed','detector','forced'):
            fn=ROOT/f'b{b}-c{c}-k{k}-{arm}.json'
            if not fn.exists():
                argv=[sys.executable,'-B',str(HERE/'gate_native.py'),str(b),str(c),str(k),arm,str(fn)]
                print('run',*argv[3:-1],flush=True)
                subprocess.run(argv,cwd=T,check=True)
            result=read(fn);trial.append(result)
            if arm=='detector' and (not result['eligible'] or result['trigger']==4):break
        assert len({z['input_sha256'] for z in trial})==len({z['logical_sha256'] for z in trial})==1
        for z in trial:
            for end in (16,32,64):
                items=z['steps'][:end]
                def get(key):return sum(x[key] for x in items)/US
                r=dict(B=b,C=c,K=k,R=end,arm=z['arm'],eligible=z['eligible'],trigger=z['trigger'] if z['trigger'] and z['trigger']<=end else None,
                    checked_after_64=z['verified_words'],prep_us=get('prep_ticks'),service_us=get('service_ticks'),gate_us=get('gate_ticks'),
                    serialized_copy_us=get('copy_clear_publish_ticks'),total_us=get('total_ticks'),
                    post4_service_p99_us=quantile([x['service_ticks'] for x in items[4:]],.99)/US,
                    peak_first4=statistics.mean(x['peak_over_mean'] for x in items[:4]),
                    conflict_first4=statistics.mean(x['conflicts_per_write'] for x in items[:4]))
                cells.append(r)
                if z['arm']=='fixed':continue
                prior=next(v for v in cells if v['arm']=='fixed' and (v['B'],v['C'],v['K'],v['R'])==(b,c,k,end))
                pairs.append(dict(B=b,C=c,K=k,R=end,arm=z['arm'],eligible=z['eligible'],trigger=r['trigger'],
                    fixed_us=prior['total_us'],tested_us=r['total_us'],serialized_saving_pct=pct(prior['total_us'],r['total_us']),
                    copy_hidden_saving_pct=pct(prior['total_us'],r['total_us']-r['serialized_copy_us']),
                    post4_service_p99_reduction_pct=pct(prior['post4_service_p99_us'],r['post4_service_p99_us']),reason=z['reason']))
    write('C-native-cells.csv',cells);write('C-native-contrasts.csv',pairs)
    for p in (LIB,HERE/'mechanisms.py',T/'src/paise/c_key_migration.py',T/'src/paise/study_backend.py',T/'configs/hardware/gpu_trace_iccd_1000.json'):src(p)
    receipt('C-native')
    print('done',len(cells),len(pairs))
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        report=sample(*map(int,sys.argv[1:4]),sys.argv[4])
        with open(sys.argv[5],'x') as f:json.dump(report,f,indent=2)
