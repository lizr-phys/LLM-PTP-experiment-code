"""Four-way native prefixes and separate matched, held-out operator replay with admission checks."""
from profiles import *
from dataclasses import replace
import importlib.util
sys.path[:0]=[str(T/'src'),str(G),str(SC)]
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,src(p))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj
GRIDS=module('coverage_rectangle',HERE/'coverage.py').ALL+module('same_input_sizes',HERE/'matched.py').PAIRED
r=module('menu',G/'evaluate-guarded-menu.py')
bound=module('prompt',G/'audit-request-boundary.py')
from admission import Allocation
hw=r.Hardware(src(r.HARDWARE))
hw.dla_model=None  # match guarded menu and native-profile.py's analytical initial packing
planner=r.load_planner()
systems={'GPU':C/'gpu-only','PAISE':C/'paise','AttAcc-placement':H/'attacc-placement-fast','LLM-PTP':C/'llm-ptp'}
def original():
    results=[];gpu={}
    for arm,base in [*systems.items(),('AB-fixed-K',O/'joint-prefix-no-c-s768-o16')]:
        t=complete(base)['timing'];manifest=read(base/'manifest.json')
        assert t['tick_hz']==HZ
        durations=[int(row['duration_ticks']) for row in table(base/'tokens.csv')]
        assert len(durations)==16 and sum(durations)==t['simulated_ticks']
        pref=sum(x['duration_ticks'] for x in t['components'] if x['phase']=='prefill')
        init=t['start_tick']-pref
        assert abs(pref-66128882807)<1 and init>=0
        for i in range(1,17):
            dec=sum(durations[:i]);req=pref+init+dec
            if arm=='GPU':gpu[i]=(dec,req)
            if i==16:assert req==t['end_tick']
            results.append(dict(system=arm,step=i,prefill_ms=pref/MS,init_ms=init/MS,cumulative_decode_ms=dec/MS,request_to_step_ms=req/MS,
               decode_speedup=gpu[i][0]/dec,request_speedup=gpu[i][1]/req,remaining_to_break_even_us=(req-gpu[i][1])/US))
    write('horizontal-native-prefix.csv',results)
    return {r['system']:r for r in results if r['step']==16}
def pair(spec,archive):
    m,b,c,k=spec
    d={}
    for seed in SEEDS:
        for front in ('dla','atu_forward'):
            p=location(spec,seed,front)
            a=read(p/'summary.json');records=table(p/'native.csv')
            assert a['tick_hz']==HZ and a['samples']==2 and a['seed']==seed
            assert a.get('frontend','atu_forward')==front
            for val in a['initialization'].values():assert ('atu_setup' in val)==(front=='atu_forward')
            z=r.read_profiles(p.parent)[(m,b,c)][k]
            assert all(int(x['pim_ticks'])>0 for x in records)
            archive.append(dict(model=m,B=b,C=c,K=k,seed=seed,frontend=front,provenance='new' if p.is_relative_to(U) else 'archived',
              sha256=a['input_sha256'],AS_us=(z['AS'].pim+z['AS'].mirror)/US,AV_us=(z['AV'].pim+z['AV'].mirror)/US,
              checks=a['numerical_checks'],max_abs_error=max(float(x['max_fp32_error']) for x in records),directory=str(p.relative_to(T))))
            d[seed,front]=z
        left,right=[d[seed,q] for q in ('dla','atu_forward')]
        for field in ('input_sha256','canonical_kv_ticks'):assert left[field]==right[field],field
        for op in ('AS','AV'):
            for key in ('rows','capacity','gpu'):assert getattr(left[op],key)==getattr(right[op],key)
    assert len({z['input_sha256'] for z in d.values()})==2
    return d
def heldout(spec,d):
    m,b,c,k=spec
    cases=[]
    for front in ('dla','atu_forward'):
        a,z=[d[seed,front] for seed in SEEDS]
        for op in ('AS','AV'):
            forecast=a[op].pim+a[op].mirror
            val=z[op].pim+z[op].mirror
            err=forecast/val-1.
            t=next(i for i in range(1,200) if abs(err)*(.8**i)<=.01)
            cases.append(dict(model=m,B=b,C=c,K=k,frontend=front,op=op,profile_us=forecast/US,test_us=val/US,error_pct=err*100,abs_error_pct=abs(err)*100,
              theory_first_update=t,theory_confirmation_calls=t+14,observed_confirmation='insufficient_two_calls'))
    return cases
def native_pack(spec):
    m,b,c,k=spec
    if (m,b,c,k)==('gpt2_small',8,768,1024):
        init=[x for x in table(H/'attacc-placement-fast/operators.csv') if x['phase']=='initialization' and x['category']=='dla']
        out={}
        for op,which in [('AS','attention_scores'),('AV','attention_values')]:
            ticks=[int(x['duration_ticks']) for x in init if x['name']==which+'.initial_dla']
            assert len(ticks)==12 and len(set(ticks))==1
            out[op]=ticks[0]
        return out
    vals={}
    for op in ('AS','AV'):
        path=U/'results/pack'/f'{m}-{b}-{c}-{k}-{op}.json'
        if not path.is_file():return None
        z=read(path)
        assert z['hardware_sha256']==sha(r.HARDWARE) and z['trace_sha256']==sha(T/'src/paise/dla_trace.py')
        assert z['ticks']>0 and z['source']==b*r.SPECS[m].hidden*(c-1)*2
        vals[op]=z['ticks']
    return vals
def correct_setup(spec,d,pack):
    for (seed,front),p in d.items():
        costs=read(location(spec,seed,front)/'summary.json')['initialization']
        for op in ('AS','AV'):
            data=costs[op]
            # One active mapping, and a second K table as in the fixed-K control.
            shadow=data.get('atu_setup',0) if op=='AS' else 0
            p[op]=replace(p[op],setup=data['transfer']+pack[op]+data.get('atu_setup',0)+shadow)
    # Same pack charges appear in the layout planner and ledger. This shape is constant within one sweep.
    def pack_cost(layout,source_bytes=None):
        from types import SimpleNamespace
        assert source_bytes==spec[1]*(spec[2]-1)*r.SPECS[spec[0]].hidden*2
        return SimpleNamespace(upper_ticks=pack['AV' if hasattr(layout,'column_blocks') else 'AS'])
    hw.pack_cost=pack_cost
def evaluate(spec,d,pack):
    m,b,c,k=spec
    rows=[]
    correct_setup(spec,d,pack)
    if m=='gpt2_small':
        ops=list(bound.prompt_operators(hw,r.SPECS[m],b,c-1,c-1,True,True))
        pre=sum(x[-1] for x in ops)
        if (b,c)==(8,768):
            witness=[z for z in table(next((O/'gpu-longer').glob('2026*'))/'operators.csv') if z['phase']=='prefill']
            assert len(ops)==len(witness)==172
            assert all((x[0],x[1],x[-1])==(y['name'],int(y['layer']),int(y['duration_ticks'])) for x,y in zip(ops,witness))
    else:pre=bound.common_prompt(m,b,c,'recorded_graph')['total_ticks']
    n=r.SPECS[m].layers
    for steps in (16,32,64,128,256):
        assert c+steps-1<=min(k,r.SPECS[m].max_sequence)
        w=r.build_workload(planner,hw,(m,b,c),steps,{k:d[SEEDS[1],'dla']})
        gpu=w.gpu_total
        for arm,front in [('GPU','dla'),('PAISE','dla'),('AttAcc-placement','dla'),('AB-fixed-K','atu_forward')]:
            prior,test=[d[seed,front] for seed in SEEDS]
            if arm=='GPU':alloc=Allocation((prior['AS'],prior['AV']),(0,0));scores=(0.,0.)
            elif arm=='AttAcc-placement':alloc=Allocation((prior['AS'],prior['AV']),(n,n));scores=(0.,0.)
            else:alloc,scores=r.original_plan(hw,w,{k:prior})
            eligible=alloc.used_rows()<=hw.pim['data_rows']
            a,v=alloc.counts
            assert 0<=a<=n and 0<=v<=n
            mode='manuscript-ema' if arm=='AB-fixed-K' else 'paise'
            base=dict(model=m,B=b,C=c,K=k,R=steps,layers=n,system=arm,AS_layers=a,AV_layers=v,allocated_rows=alloc.used_rows(),fits=int(eligible),prefill_ms=pre/MS)
            def score(scale):
                z=dict(test)
                for op in ('AS','AV'):
                    p=test[op];z[op]=replace(p,pim=round(scale*p.pim),mirror=round(scale*p.mirror))
                total=r.manuscript_ticks(hw,w,{k:z},alloc,scores,mode)
                init=sum(z[x].setup*y for x,y in zip(('AS','AV'),alloc.counts))
                if arm=='GPU':assert gpu==total
                return total,init
            if eligible:
                cost,init=score(1)
                dec=cost-init
                assert dec>0
                s=[(gpu+pre)/(score(f)[0]+pre) for f in (.9,1,1.1)]
            rows.append(dict(**base,break_even_init_ms=(gpu-dec)/MS if eligible else None,init_ms=init/MS if eligible else None,decode_ms=dec/MS if eligible else None,request_ms=(cost+pre)/MS if eligible else None,
                decode_speedup=gpu/dec if eligible else None,request_speedup=s[1] if eligible else None,
                request_at_minus10pct=s[0] if eligible else None,request_at_plus10pct=s[2] if eligible else None))
    return rows
def main():
    for f in (T/hw.pim['device_ini'],T/hw.pim['system_ini'],T/'src/paise/dla_trace.py',T/'src/paise/hardware.py',G/'guarded_cost.py',SC/'admission.py',SC/'choose-dual-prefix.py',PROF,LIB,HERE/'profiles.py'):src(f)
    assert hw.tick_hz==HZ
    anchor=original();grid=[];pairs=[];errors=[];pending=[]
    for spec in GRIDS:
        if not all((location(spec,seed,front)/'summary.json').exists() for seed in SEEDS for front in ('dla','atu_forward')):
            pending.append(spec);continue
        print('evaluating',spec,flush=True)
        d=pair(spec,pairs);errors.extend(heldout(spec,d))
        pack=native_pack(spec)
        if pack is None:
            pending.append(spec);continue
        grid.extend(evaluate(spec,d,pack))
    assert len(grid)==(len(GRIDS)-len(pending))*20
    verify=[]
    for z in grid:
        if (z['model'],z['B'],z['C'],z['R'])==('gpt2_small',8,768,16):
            y=anchor[z['system']]
            verify.append(dict(system=z['system'],AS=z['AS_layers'],AV=z['AV_layers'],native_init_ms=y['init_ms'],replay_init_ms=z['init_ms'],
              native_decode_ms=y['cumulative_decode_ms'],replay_decode_ms=z['decode_ms'],decode_error_pct=-pct(y['cumulative_decode_ms'],z['decode_ms']),
              native_request_ms=y['request_to_step_ms'],replay_request_ms=z['request_ms'],request_error_pct=-pct(y['request_to_step_ms'],z['request_ms'])))
    summary=[]
    for (m,h,arm),q in groups(grid,'model','R','system').items():
        x=[w for w in q if w['fits']]
        count=lambda key,val: sum(w[key]>val+1e-10 for w in x)
        summary.append(dict(model=m,R=h,system=arm,eligible=len(x),excluded=len(q)-len(x),all_gpu=sum(w['AS_layers']==w['AV_layers']==0 for w in x),
            faster_decode=count('decode_speedup',1),faster_request=count('request_speedup',1),
            equal_request=sum(abs(w['request_speedup']-1)<1e-10 for w in x),slower_request=sum(w['request_speedup']<1-1e-10 for w in x),
            still_faster_plus10pct=count('request_at_plus10pct',1)))
    write('horizontal-paired-profiles.csv',pairs);write('horizontal-replay.csv',grid);write('horizontal-by-model.csv',summary)
    write('iteration-heldout.csv',errors)
    if verify:write('horizontal-anchor-check.csv',verify)
    report=dict(pending=pending,shapes=len(pairs)//4,pack_complete_shapes=len(grid)//20,profile_groups=len(pairs),new_profiles=sum(x['provenance']=='new' for x in pairs),
               checks=sum(x['checks'] for x in pairs),rows=len(grid),capacity_exclusions=sum(not x['fits'] for x in grid),crosscheck=len(verify),
               invariant='Common GPU prefill at C-1 positions. GPT single full prefix with logits. Llama recorded graph model. Trace pack, profile transfer, K shadow setup included. Base C768 packing from same-platform archive. Fixed PIM sample at C, GPU grows each step. C remapping off. Two samples per seed and shape. Predictions, not closed-loop runs.')
    print(report)
    dump('horizontal-qa.json',report);receipt('horizontal')
if __name__=='__main__':main()
